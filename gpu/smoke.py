"""Single-GPU compatibility check. Run from the repository root with python -m gpu.smoke."""

import argparse
import json
from pathlib import Path
from time import monotonic

from prepare import MODEL, REVISION

ROOT = Path("outputs/gpu")
PROBE = "Sales rose from 40 to 52. Return only a FinQA subtraction program for the increase."


def prompt(tok, question):
    return tok.apply_chat_template([{"role": "user", "content": question}],
                                   tokenize=False, enable_thinking=False, add_generation_prompt=True)


def example(tok, a, b):
    question = f"Revenue rose from {a} to {b}. Return only a FinQA subtraction program for the increase."
    prefix = tok.encode(prompt(tok, question), add_special_tokens=False)
    target = tok.encode(f"subtract({b}, {a})", add_special_tokens=False) + [tok.eos_token_id]
    return prefix + target, [-100] * len(prefix) + target


def train():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0})
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                            target_modules=["q_proj", "v_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable parameters", sum(p.numel() for p in params))
    optimizer = torch.optim.AdamW(params, lr=0.0002)
    model.train()
    for a, b in [(18, 27), (55, 82), (32, 74)]:
        ids, labels = example(tok, a, b)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=torch.tensor([ids], device="cuda"),
                     labels=torch.tensor([labels], device="cuda"), use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        if norm.item() == 0:
            raise RuntimeError("No gradient")
        optimizer.step()
        print(json.dumps(dict(loss=loss.item(), gradient_norm=norm.item())))
    model.eval()
    model.save_pretrained(ROOT / "adapter")
    probe = tok(prompt(tok, PROBE), add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.no_grad():
        before = model(**probe).logits[0, -1].float()
        merged = model.merge_and_unload(safe_merge=True).eval()
        after = merged(**probe).logits[0, -1].float()
        similarity = torch.cosine_similarity(before, after, dim=0).item()
        print(json.dumps(dict(merge_cosine=similarity, same_top_token=bool(before.argmax() == after.argmax()))))
        if not similarity >= 0.999:
            raise RuntimeError("Merge check failed")
    merged.save_pretrained(ROOT / "merged")
    tok.save_pretrained(ROOT / "merged")


def compress():
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ROOT / "merged")
    model = AutoModelForCausalLM.from_pretrained(ROOT / "merged", dtype=torch.bfloat16, device_map={"": 0})
    texts = [prompt(tok, f"Costs fell from {i+93} to {i}. What was the percentage decrease?")
             for i in range(11, 19)]
    dataset = Dataset.from_dict(tok(texts, add_special_tokens=False))
    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
    oneshot(model=model, dataset=dataset, recipe=recipe, num_calibration_samples=len(texts),
            max_seq_length=256)
    model.save_pretrained(ROOT / "w4a16", save_compressed=True)
    tok.save_pretrained(ROOT / "w4a16")
    config = json.loads((ROOT / "w4a16/config.json").read_bytes())
    if not config.get("quantization_config"):
        raise RuntimeError("Missing quantization metadata")


def serve(stage):
    from vllm import LLM, SamplingParams

    source = dict(model=MODEL, revision=REVISION) if stage == "base" else dict(model=str(ROOT / stage))
    llm = LLM(**source, dtype="bfloat16", max_model_len=2048, enforce_eager=True,
              gpu_memory_utilization=0.8, max_num_seqs=1)
    result = llm.generate([prompt(llm.get_tokenizer(), PROBE)],
                          SamplingParams(temperature=0, max_tokens=48))[0].outputs[0]
    if not result.text.strip():
        raise RuntimeError("Empty generation")
    print(json.dumps(dict(stage=stage, completion=result.text, finish=result.finish_reason)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["base", "train", "merged", "compress", "w4a16"])
    stage = parser.parse_args().stage
    start = monotonic()
    print(stage, MODEL, REVISION)
    if stage in ("train", "compress"):
        import torch
        (train if stage == "train" else compress)()
        print("Peak allocated CUDA bytes", torch.cuda.max_memory_allocated())
    else:
        serve(stage)
    print(stage, "completed in seconds", round(monotonic() - start, 2))
