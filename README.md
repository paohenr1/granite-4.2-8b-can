# granite-4.2-8b-can

How often can Granite translate a financial question into a calculation that runs and returns the correct value?

Structured output produced **13 correct answers on 32 FinQA development questions**, compared with five using worked examples and one with the original prompt. Sixteen structured programs ran but returned a value that differed from the reference.

| Local experiment | Executable | Correct | Truncated |
| --- | ---: | ---: | ---: |
| 001 · Direct program | 4/32 | 1/32 | 10 |
| 003 · Worked examples | 15/32 | 5/32 | 6 |
| 004 + 004B · JSON calculation plan | 29/32 | 13/32 | 0 |

These runs used untuned Granite 4.2 8B Q4_K_M through Ollama. The same questions informed prompt development. Both the instructions and decoding constraints changed. See the [research log](RESEARCH.md) for paired comparisons, disputed labels and limitations. Training and GPU measurements are pending.

## Run the FinQA baseline on CPU

The evaluator runs on Python 3.14 with [uv](https://docs.astral.sh/uv/). From the repository root, run the commands below. On Windows, replace `.venv/bin/python` with `.venv/Scripts/python.exe`.

```sh
uv venv --python 3.14
uv pip install -r requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python finqa.py
.venv/bin/python finqa.py --replay
```

The first run downloads the [FinQA executor and development data](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742) as needed. The script checks SHA-256 digests before loading either file. Both stay in the ignored `outputs/` directory.

| CPU check | Correct | Missing | Invalid | Execution accuracy |
| --- | ---: | ---: | ---: | ---: |
| Table difference | 6/883 | 238 | 0 | 0.68% |
| Reference program replay | 883/883 | 0 | 0 | 100% |

The default rule skips the header and subtracts the second value from the first in the first row with two parseable value cells after the label. It ignores the question. Replay executes the provided solutions to check the scoring pipeline. These two checks use no model predictions.

### Score generated programs

Pass a JSON object mapping FinQA development IDs to program strings with `.venv/bin/python finqa.py --predictions outputs/predictions.json`. Use FinQA syntax such as `subtract(1250, 1000), divide(#0, 1000)`. Separate arguments and steps with a comma and a space.

The scorer compares execution results with `qa.exe_ans`. Missing and invalid programs count against all 883 questions. Unknown or duplicate IDs stop the run. This measures execution accuracy only. Different programs can produce the same answer.

## Prepare Granite prompts on CPU

Run `.venv/bin/python prepare.py` after installing the dependencies above. The command downloads six tokenizer and configuration files from [the pinned IBM release](https://huggingface.co/ibm-granite/granite-4.2-8b/tree/a7042144125ce5ae64f89610e8289647fc000b9a) to `models/granite-4.2-8b/`. It verifies each SHA-256 digest on every run. The prompt test also downloads these files on first use. Model weights and PyTorch are unnecessary for this step.

The script sorts development IDs by SHA-256 and takes the first 32. It renders each full document and question with thinking disabled and writes the ID, formatted prompt and token count to `outputs/finqa-smoke.jsonl`. Both download and output directories are Git-ignored. The prompts already include the assistant prefix. Pass them directly to a completion endpoint without applying a second chat template.

This sample checks the inference pipeline. Use all 883 development questions for the planned comparison. The CPU command generates no predictions.

## Run the 32-question sample

Prepare the prompts first. For the local CPU run, install Ollama and run the following commands.

```sh
ollama pull granite4.2:8b
.venv/bin/python ollama_eval.py
.venv/bin/python ollama_eval.py --worked
.venv/bin/python compare_prompts.py
.venv/bin/python structured_eval.py
.venv/bin/python structured_eval.py --extend
```

The last two commands evaluate eight questions and then the remaining 24. The extension checks the first eight cached responses and writes the combined comparison to `outputs/ollama-004b/report.md`. Run `.venv/bin/python audit_finqa.py` independently to compare written answers with execution targets.

The [local runner](ollama_eval.py) sends the prepared text directly to Ollama on localhost. It saves each completed response in `outputs/ollama-smoke/` and reuses matching records on restart. Move that directory aside before starting an independent run. Compare the model digest in the output with the [research log](RESEARCH.md#local-granite-results) because tags can change.

### Planned GPU run

The [GPU smoke test](gpu/README.md) covers training, merging, quantization and offline inference. The separate HTTP client has only been tested with a temporary HTTP server.

In a separate vLLM environment on the GPU host, start the server from the same machine as the client. This step downloads the model weights if the server has no cached copy.

```sh
vllm serve ibm-granite/granite-4.2-8b --revision a7042144125ce5ae64f89610e8289647fc000b9a --dtype bfloat16 --host 127.0.0.1 --port 8000 --max-model-len 4096
```

From the repository root in the CPU environment, run `.venv/bin/python infer.py`. The client sends one prompt at a time to the local completions endpoint. It uses [IBM’s sampling settings](https://www.ibm.com/granite/docs/models/granite4-2) with temperature 1.0, top-p 0.95, seed 42 and a 256-token output limit.

The client prints execution accuracy over the 32 selected rows and saves raw responses, prompt hashes and settings in `outputs/granite-smoke.jsonl`. It checks prompt token counts but cannot independently confirm the server revision. Keep the server launch command and version with the results. A stopped run leaves a partial log. Use `--output outputs/retry.jsonl` for a fresh run. This log differs from the full-split prediction map accepted by `finqa.py`.

## What counts as a correct answer?

Suppose a filing reports revenue of C$1,250 million this year and C$1,000 million last year. The growth rate is 25%. On the Canadian checks, an answer that cites the wrong year fails even if it gives 25%. If the filing omits the prior year, the model should say it lacks enough information.

## Planned comparisons

| Question | Comparison | Measure |
| --- | --- | --- |
| Does tuning improve financial reasoning? | Untuned and tuned Granite at BF16 | FinQA execution accuracy and IFEval strict prompt accuracy |
| Does calibration data matter? | General and financial examples with equal token budgets | Questions gained and lost after W4A16 compression |
| Which format offers the best serving performance? | BF16, W4A16 and NVFP4 on the same GPU | Accuracy, peak memory, time to first token, p95 latency and throughput |

The [evaluation protocol](technical-plan.md#evaluation) explains how to select questions, check answers and keep the Canadian examples separate from public benchmark scores.

## References

- [IBM Granite 4.2 8B](https://huggingface.co/ibm-granite/granite-4.2-8b) provides the starting weights.
- [vLLM LLM Compressor](https://github.com/vllm-project/llm-compressor) provides compression recipes and examples.
- [IBM’s Granite 4.2 8B NVFP4 model card](https://huggingface.co/ibm-granite/granite-4.2-8b-nvfp4) documents a quantized release of the original model. The planned comparison uses the same merged checkpoint for both quantized formats.
