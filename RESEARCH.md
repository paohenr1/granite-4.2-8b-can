# Financial reasoning evaluation

## Results on 32 matched development questions

Structured generation yielded 13 correct answers (40.6%) and 29 executable programs (90.6%). It retained all five correct answers from the worked prompt and added eight. Sixteen executable programs disagreed with the reference. The main remaining question is whether tuning improves operand selection and arithmetic under a fixed output format.

| Subset | Original | Worked examples | Structured |
| --- | ---: | ---: | ---: |
| First 8 | 0/8 | 1/8 | 3/8 |
| Remaining 24 | 1/24 | 4/24 | 10/24 |
| All 32 | 1/32 | 5/32 | 13/32 |

The [paired results](results.csv) use the original execution targets throughout. These are development observations from one quantized checkpoint. They cannot establish a quantization effect or predict held-out accuracy.

## FinQA execution accuracy

The [baseline](finqa.py) skips the table header and finds the first row with two parseable values immediately after the row label. It subtracts the second value from the first. If no row qualifies, the question counts as missing.

The scorer compares the output of the [pinned FinQA executor](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py) with the stored answer. Every question in the selected set contributes to the denominator, including missing predictions and invalid programs.

| Question set | Program source | Correct | Missing | Invalid | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Development (883) | Table subtraction | 6 | 238 | 0 | 0.68% |
| Development (883) | Reference replay | 883 | 0 | 0 | 100% |
| Fixed sample (32) | Table subtraction | 0 | 9 | 0 | 0% |
| Fixed sample (32) | Reference replay | 32 | 0 | 0 | 100% |

Replaying the reference programs reproduced every stored answer. A shared error in a program and its answer key would go undetected. The [scoring tests](test_finqa.py) also check two distinct failure modes. Reversing the operands in a subtraction produces a valid program with the wrong result. Division by zero produces an invalid program.

## Evidence checks on a Canadian filing

Four calculations use consolidated figures from [Shopify’s FY2025 annual report](https://www.sec.gov/Archives/edgar/data/1594805/000159480526000007/shop-20251231.htm). Verification covered reporting periods, units and agreement between annual figures and the sum of quarterly results. The inputs below are in millions of US dollars.

| Measure | Calculation | Result |
| --- | --- | ---: |
| Revenue growth, FY2024 to FY2025 | (11,556 − 8,880) / 8,880 | 30.14% |
| Gross margin, FY2025 | 5,555 / 11,556 | 48.07% |
| Operating margin, FY2025 | 1,468 / 11,556 | 12.70% |
| Operating expense growth, FY2024 to FY2025 | (4,087 − 3,397) / 3,397 | 20.31% |

The filing reports revenue growth of 30% and gross margin of 48%. Both agree with the calculations at the filing’s precision. An answer key should specify whether the question asks for the published percentage or a calculation from the displayed amounts.

### Sensitivity to incorrect evidence

Each calculation underwent six checks. The first two established that the scorer accepted the verified calculation and rejected reversed operands. The other four kept the arithmetic fixed and changed one evidence field at a time.

| Case | Numerical result accepted | Result and evidence accepted |
| --- | ---: | ---: |
| Verified calculation and evidence | 4/4 | 4/4 |
| Reversed operands | 0/4 | 0/4 |
| Segment citation substituted | 4/4 | 0/4 |
| Incorrect currency | 4/4 | 0/4 |
| Incorrect reporting period | 4/4 | 0/4 |
| Incorrect scale | 4/4 | 0/4 |

The numerical scorer receives only the program and table, so changing a citation cannot affect its score. The combined check also requires an exact match with manually verified evidence. It rejected all 16 substitutions. This single-filing exercise leaves two questions open. How often will a model make these errors, and how should the scorer handle an alternative citation that supports the same fact?

## Inference readiness

The [preparation script](prepare.py) sorts development question IDs by SHA-256 digest and selects the first 32 without consulting answers. Of the selected reference programs, 13 begin with subtraction and 10 with division. One answer changes accuracy by 3.125 percentage points. The sample serves as an integration check. Model comparisons will use the full development split.

The [pinned Granite tokenizer](https://huggingface.co/ibm-granite/granite-4.2-8b/tree/a7042144125ce5ae64f89610e8289647fc000b9a) produced 31,428 input tokens across 32 prompts, with 539 to 1,628 tokens per prompt. A second run from an empty cache produced a byte-identical JSONL file on the same machine.

A temporary local HTTP server returned the reference programs through the completions endpoint. The [inference client](infer.py) scored 32/32. It verifies the ordered question IDs and scores only the selected rows. Applying the full-split denominator to those same responses would yield 32/883.

The [HTTP test](test_infer.py) supplied a correct calculation marked as truncated. The client preserved the raw text and classified the response as invalid. Tests also cover prompt token counts, sample membership and protection against overwriting an existing run.

## Local Granite results

### Experiment 001 - Direct program generation

Untuned Granite returned four executable programs in 32 attempts. One matched the FinQA answer key (3.125% execution accuracy). All 32 prompt hashes, question IDs and input token counts matched the prepared sample.

| Outcome | Questions |
| --- | ---: |
| Correct | 1 |
| Executable with incorrect result | 3 |
| Invalid after a normal stop | 18 |
| Output limit reached | 10 |

The [local runner](ollama_eval.py) used Ollama 0.40.25 on an Intel Core i7-1165G7 CPU with `granite4.2:8b` (GGUF Q4_K_M, digest `f586c02fdecdf151b656207c339aa003997345774a41768bac1fd6d2fb85913b`). Requests used raw prompts with thinking disabled, a 4,096-token context, a 256-token generation limit, seed 42, temperature 1.0 and top-p 0.95. Ollama reported 55.77 minutes of cumulative request time and a median of 93.65 seconds per request. These timings include loading and prompt processing.

Question 13 used the correct table operation but replaced spaces in the row label with underscores. Question 20 began with both reference operations, then appended two more that changed the result. Question 30 multiplied a fraction by 100 where the reference expected the fraction itself. The one correct answer reproduced the reference table-average program.

Scoring the ten truncated responses verbatim recovered no additional valid programs. This check cannot predict how those responses would have continued with a higher limit. The 18 invalid responses that stopped before the limit motivated the prompt changes in Experiment 003.

This run measures one prompt and one quantized model on a development subset. It cannot establish the effect of quantization or the accuracy of BF16 Granite.

[Reproduce the CPU checks](README.md#run-the-finqa-baseline-on-cpu) · [Run the 32-question sample](README.md#run-the-32-question-sample)

## Experiment 003 — Worked examples and program syntax

**Hypothesis recorded before inference.** Explicit rules for references, row labels and stopping, paired with synthetic examples, should raise the number of executable programs above 4/32. The primary outcome is execution accuracy against the same 32 answers. Report executable programs and truncations separately to distinguish better formatting from better answers.

Only the system instructions change. Experiment 001 supplies the question order, documents, model digest, sampling parameters, 256-token limit and scorer. The new examples illustrate operations without using the sample’s reference programs. Reviewing baseline errors informed the prompt, so this comparison measures development performance. A separate sample is necessary to assess generalization.

**Interim inspection after nine responses.** Question 2 illustrates a formatting gain. The baseline mixed prose and calculations. The revised answer returned just the subtraction and division needed to compute growth. Question 5 now executes but divides the current value by the prior value without subtracting one. Question 9 stopped after 15 tokens instead of reaching the limit, but its first operation refers to results that do not yet exist. The remaining requests used the same prompt.

### Paired results for Experiment 003

| Outcome | 001 - Original | 003 - Worked examples |
| --- | ---: | ---: |
| Correct | 1 | 5 |
| Executable but wrong | 3 | 10 |
| Invalid after normal stop | 18 | 11 |
| Truncated | 10 | 6 |

Execution accuracy changed from 3.125% to 15.625% (+12.500 percentage points). The revised prompt gained 4 correct answers and lost 0. Executable programs accounted for 4/32 original responses and 15/32 revised responses.

The comparison holds decoding settings fixed. Instructions and examples changed together, so their individual effects remain unresolved. This sample informed the revision.

Run `python ollama_eval.py --worked` after the original run, then `python compare_prompts.py` to verify both sets of prompts and score the saved pairs.

### Error analysis and runtime

The four gains occurred on questions 2, 12, 13 and 29. All four baseline responses were invalid or truncated. The one previously correct answer (31) remained correct. None of the three executable but incorrect baseline answers became correct.

On questions 7, 24 and 26, removing the final multiplication by 100 reproduced the reference result in the executor. This diagnostic edit leaves the official score unchanged. Seven invalid answers (9, 10, 15, 16, 17, 18 and 25) used step references before computing the referenced values or treated them as variable assignments.

Total input tokens rose from 31,428 to 37,892. Generated tokens fell from 3,728 to 2,036. Cumulative request time fell from 55.77 to 45.70 minutes on the local CPU. The two runs did not control cache state or concurrent load, so the timing difference is descriptive.

The next comparison retained the token limit and adapted the examples to structured output.

## Experiment 004 — Constrained calculation plans

**Hypothesis recorded before inference.** A JSON schema for calculator steps should increase the number of executable programs. Accuracy remains the primary outcome. The [screening run](structured_eval.py) uses the first eight questions in the original hash order, with paired rescoring of the saved 001 and 003 responses. The selection is fixed but already inspected during development.

The five worked examples retain their original mathematics in JSON form. Ollama constrains the response shape and operation names. The converter checks operands, table labels and references to completed steps before passing the program to the same FinQA executor. The model, sampling settings and 256-token cap remain fixed. JSON consumes more tokens per step, so truncation is a separate outcome.

### Experiment 004 results

| Outcome | 001 | 003 | 004 |
| --- | ---: | ---: | ---: |
| Correct | 0 | 1 | 3 |
| Executable | 1 | 4 | 7 |
| Executable but wrong | 1 | 3 | 4 |
| Conversion failed | 0 | 0 | 1 |
| Invalid program | 6 | 3 | 0 |
| Truncated | 1 | 1 | 0 |

Conversion failures count as misses. Each question moves accuracy by 12.5 percentage points. The format instructions and decoding constraint changed together, so this screen cannot isolate their effects.

### Review of the eight paired responses

All three correct programs in 004 answered growth-rate questions (2, 5 and 6). The gains over 003 came from questions 5 and 6. Four programs executed but disagreed with the reference result. Question 1 used a column label where the row aggregation required `none`. The schema therefore prevented malformed JSON without guaranteeing valid calculator arguments.

Question 3 (`MSI/2006/page_61.pdf-4`) exposes a discrepancy in the [FinQA development data](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/dataset/dev.json). Net rental expenses of 241, 250 and 205 million average to 232 million, matching the written answer and the model output. The reference program adds 3 to their sum and divides by 2, producing the stored execution target of 349.5. The primary score retains the original target. This example warrants a separate annotation review before attributing every disagreement to model reasoning.

Cumulative Ollama request times on these eight inputs were 12.22 minutes (001), 12.08 (003) and 9.65 (004). The runs generated 491, 368 and 498 tokens respectively. Uncontrolled CPU load and cache state preclude a speedup claim.

### Extension to questions 9–32 (004B)

The same schema and sampling settings yielded 22 executable programs among the remaining 24 questions. Ten matched the reference, including all four that the worked prompt answered correctly. None reached the token limit. One response used a forward reference and one failed during execution.

The model answered question 15 with `divide(2100, 21963)`. This correctly converts billions to millions, but the stored execution target uses mixed units. The audit below explains why this counts as a miss. The remaining cases include genuine reasoning errors. Question 19 selected 24.4 instead of 26.3 for the first operand.

## FinQA development label audit

All 883 unique development IDs replayed to the stored execution targets. The [audit](audit_finqa.py) separately compared the written answer with the target. **96 numeric pairs (10.9% of all records) fell outside the comparison rules.** These are review candidates. The audit does not establish an annotation error rate.

| Written answer compared with execution target | Records |
| --- | ---: |
| Exact numeric match without a percent sign | 221 |
| Compatible with displayed precision | 90 |
| Percentage compatible with a fractional target | 428 |
| Percentage compatible only with a target on the 0–100 scale | 17 |
| Matching yes/no answer | 10 |
| Numeric disagreement | 96 |
| Blank answer | 12 |
| Text or unit expressions requiring review | 9 |

The numeric tolerance is half the last displayed unit plus half a unit at the executor’s five-decimal precision. For percentages the audit first multiplies the target and its rounding allowance by 100, then checks the unscaled interpretation if needed. It preserves signs and does not infer missing units. Of 492 answers with a percent sign, 47 matched neither convention. A compatible value can still come from the wrong evidence.

Four of the 32 selected questions triggered disagreement. Review used the evidence supplied in the [pinned development split](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/dataset/dev.json).

| Question | Record | Evidence and interpretation |
| --- | --- | --- |
| 3 | MSI/2006/page_61.pdf-4 | The three annual amounts average to 232, agreeing with the written answer. The program returns 349.5. |
| 15 | UNP/2013/page_54.pdf-2 | The numerator is 2.1 billion and the denominator is 21,963 million. Converting both to millions gives 2,100 / 21,963, about 9.6%. The program divides 2.1 by 21,963. |
| 18 | TSCO/2017/page_31.pdf-2 | Two indexes start at 100 and end at 286.13 and 211.67. The growth difference is 74.46 percentage points, consistent with the program. The written answer is 73.4%. |
| 32 | TROW/2010/page_22.pdf-3 | A decrease from 38.4% to 37.1% is 1.3 percentage points or about 3.39% relative. The program measures the former. The written answer of 1.2% matches neither. |

A further sign discrepancy appears in ETR/2011/page_341.pdf-3. Revenue rose from 536.7 to 555.3 million. The written change of 18.6 agrees with those totals. The reference adds 0.3 rather than subtracting it from 18.9.

Run `python audit_finqa.py` to regenerate `outputs/finqa-audit.json`. All official scores retain the original targets. The review provides no basis for substituting written answers across the split.
