# Financial reasoning evaluation

A subtraction rule that ignored the question matched **6 of 883 FinQA answers (0.68%)**. In a separate check using one annual report, all 16 calculations with deliberately altered supporting evidence retained the correct numerical result.

These findings motivate reporting execution accuracy and evidence correctness separately. The results below cover the evaluation pipeline. Granite predictions and GPU measurements are pending.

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

## Next experiment

With thinking disabled, how often does untuned Granite return an executable program without editing? The first run will separate truncated responses, malformed programs and executable programs with incorrect answers. This breakdown will guide the review of arithmetic errors.

[Reproduce the CPU checks](README.md#run-the-finqa-baseline-on-cpu) · [Run the 32-question sample](README.md#run-the-32-question-sample)
