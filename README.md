# granite-4.2-8b-can

How much memory can we save by compressing Granite 4.2 8B before it starts making more mistakes on financial calculations?

This study will compare a finance-tuned BF16 model with two 4-bit versions, W4A16 and NVFP4. Canadian public filings provide a small set of checks for errors that a numerical score can miss.

**Status** — Experiment design. This repository contains the [technical plan](technical-plan.md). Training code, checkpoints and measurements are still pending. There is nothing to install or run yet.

## What counts as a correct answer?

Suppose a filing reports revenue of C$1,250 million this year and C$1,000 million last year. The growth rate is 25%. On the Canadian checks, an answer that cites the wrong year fails even if it gives 25%. If the filing omits the prior year, the model should say it lacks enough information.

## Planned comparisons

| Question | Comparison | Measure |
| --- | --- | --- |
| Does tuning improve financial reasoning? | Untuned and tuned Granite at BF16 | FinQA execution accuracy and IFEval strict prompt accuracy |
| Does calibration data matter? | General and financial examples with equal token budgets | Questions gained and lost after W4A16 compression |
| Which version should we serve? | BF16, W4A16 and NVFP4 on the same GPU | Accuracy, peak memory, time to first token, p95 latency and throughput |

The first milestone is a reproducible untuned baseline. The [evaluation protocol](technical-plan.md#evaluation) explains how to select questions, check answers and keep the Canadian examples separate from public benchmark scores.

## References

- [IBM Granite 4.2 8B](https://huggingface.co/ibm-granite/granite-4.2-8b) provides the starting weights.
- [vLLM LLM Compressor](https://github.com/vllm-project/llm-compressor) provides compression recipes and examples.
- [IBM’s Granite 4.2 8B NVFP4 model card](https://huggingface.co/ibm-granite/granite-4.2-8b-nvfp4) documents a quantized release of the original model. We will quantize our own merged checkpoint for a matched comparison.
