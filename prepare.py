"""Prepare a deterministic FinQA smoke sample without loading model weights."""

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

import finqa

MODEL = "ibm-granite/granite-4.2-8b"
REVISION = "a7042144125ce5ae64f89610e8289647fc000b9a"
FILES = {
    "chat_template.jinja": "f0ba43f79b3cabca5e5a7584c77aec92f49feae45cdf7779c87d9fc54cd90258",
    "config.json": "85611f4e34633d4e148e6a5f64bc2d3a23ebbc2b014bc87fbda764eecf261cd9",
    "generation_config.json": "1b9baf0a7959d31d7fb58ff6b506c27d09a73d395cadccc7e6dd1d4b7e43fd9d",
    "special_tokens_map.json": "e9435fefd6d838fd9fcbbc44b97a8e3ff322be7f6dfb7e4fd2468586574bb52b",
    "tokenizer_config.json": "2007f26df166ed10a2d6fa881c1c8f3cdd151e451469f59b274897f14449835f",
    "tokenizer.json": "883975314d58743726347caaf2c32ac89afd5ad57222cffbc4f052f2ab27b2d7",
}

INSTRUCTIONS = """Return only a FinQA program. Separate arguments and steps with comma-space.
Use add, subtract, multiply, divide, exp, greater, table_sum, table_average, table_min or table_max.
Reference prior steps with #0, #1, etc. Use raw numbers without thousands separators.
Example for growth as a fraction: subtract(120, 100), divide(#0, 100)
Example for a row total: table_sum(sales, none)"""


def tokenizer():
    folder = Path("models/granite-4.2-8b")
    for filename, digest in FILES.items():
        finqa.artifact(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{filename}",
                       folder / filename, digest)
    return AutoTokenizer.from_pretrained(folder, local_files_only=True)


def messages(row, instructions=INSTRUCTIONS):
    table = "\n".join(" | ".join(cells) for cells in row["table"])
    document = "\n".join([*row["pre_text"], table, *row["post_text"]])
    return [{"role": "system", "content": instructions},
            {"role": "user", "content": document + "\nQuestion: " + row["qa"]["question"]}]


def prepare(row, tok, instructions=INSTRUCTIONS):
    prompt = tok.apply_chat_template(messages(row, instructions), tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(prompt, add_special_tokens=False)
    return {"id": row["id"], "prompt": prompt, "tokens": len(ids)}


def smoke_rows():
    return sorted(finqa.development_rows(),
                  key=lambda row: hashlib.sha256(row["id"].encode()).digest())[:32]


def main():
    tok = tokenizer()
    rows = smoke_rows()
    samples = [prepare(row, tok) for row in rows]
    path = Path("outputs/finqa-smoke.jsonl")
    path.write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")
    counts = [s["tokens"] for s in samples]
    print(f"{path}: {len(samples)} prompts, {sum(counts)} tokens, range {min(counts)}-{max(counts)}")


if __name__ == "__main__":
    main()
