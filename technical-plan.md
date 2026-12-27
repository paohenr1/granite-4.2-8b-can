# Technical plan

Use [Granite 4.2 8B](https://www.ibm.com/granite/docs/models/granite4-2) for all primary comparisons. Its tool calling supports calculator use, and its BF16 weights occupy roughly 16 GB before runtime overhead. Measure peak memory during training and serving separately.

## Evaluation

- Use the [CPU evaluator](README.md#run-the-finqa-baseline-on-cpu) to compare generated programs on the same 883 FinQA development questions. Reserve the test split for final evaluation. Use [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) to detect instruction-following regressions.
- Freeze split names, item IDs, model and tokenizer revisions, prompts, thinking mode, decoding settings and scorer versions. Report subsets as subsets. Record paired wins and losses for each model comparison.
- Prepare ten development questions from Canadian issuers and ten held-out questions from different issuers. Keep translations and restatements together. Check the value, reporting period, currency, scale and cited source. Count unsupported answers and unnecessary refusals separately. Report raw counts given the small sample.
- For a retrieval check, place the same evidence at different positions among distractors in 4K and 16K token inputs. Score source selection separately from answer accuracy. Keep these results separate from runs that supply the relevant excerpt directly.

## Training

The [GPU compatibility test](gpu/README.md) uses synthetic data on an L40S to check the training and compression software before the full comparison. Its outputs provide no evidence of accuracy gains.

Start with verified programs from the FinQA training split. Check permissions, execute the programs and inspect converted examples. Exclude evaluation sources from training and calibration. Record possible overlap with pretraining data.

Run a few LoRA updates on BF16 weights before a full epoch. Inspect target layers, loss masks, truncation, gradients, peak memory and tokens per second. Compare adapter and merged outputs on fixed examples. Evaluate the untuned and tuned models with identical inputs. For calculator-assisted cases, check both the operands and the executed result.

## Compression and serving

Build W4A16 GPTQ and NVFP4 from the same merged weights with [LLM Compressor](https://github.com/vllm-project/llm-compressor). Save calibration IDs, token counts, layer exclusions and group sizes. Compare general and financial calibration on W4A16 with equal token budgets. Repeat both draws before claiming an advantage.

Reload each checkpoint in vLLM on one RTX PRO 6000 Blackwell. Verify execution dtypes and kernels. Compare the same requests at concurrency 1 and 8 across all three formats. Fix output limits, cache state and warm-up. Repeat timed runs and record errors, peak VRAM, time to first token, p95 end-to-end latency and tokens per second.

Inspect a profiler trace, change one setting and repeat the affected workload. Publish the commands, environment, results and failures alongside the model card. Report which questions regressed and what each format saved. Keep BF16 as the default if the evidence for switching is weak.
