# Research log

## Can I trust the score before I run Granite?

I started with a deliberately weak rule. Skip the table header, find the first row with two usable numbers and subtract the second from the first. The rule never reads the question. It still got six answers right.

That result changed how I read execution accuracy. A match tells me that the program produced the expected value. To find out whether it used the right evidence, I need to inspect the operands. I kept those checks separate so that the public FinQA score retains its usual meaning.

### Checking the arithmetic

I ran the [FinQA executor](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py) on the development split. The [wrapper](finqa.py) checks the file digests and counts missing and invalid answers against the denominator.

| Input | Correct | Missing | Invalid |
| --- | ---: | ---: | ---: |
| Table subtraction, full development split | 6 / 883 | 238 | 0 |
| Reference programs, full development split | 883 / 883 | 0 | 0 |
| Table subtraction, fixed sample | 0 / 32 | 9 | 0 |
| Reference programs, fixed sample | 32 / 32 | 0 | 0 |

The replay checks whether my environment reproduces the stored answers. It cannot detect a mistake shared by a reference program and its answer key. I also tried swapping the operands in a subtraction and dividing by zero. The [tests](test_finqa.py) distinguish a valid program with a wrong result from a program that fails to execute.

### A filing example

For a separate manual check I used [Shopify’s FY2025 annual report](https://www.sec.gov/Archives/edgar/data/1594805/000159480526000007/shop-20251231.htm). I matched the reporting dates, units and consolidated revenue figures, then checked the annual totals against the quarterly results. All inputs below are in millions of US dollars.

| Question | Calculation | Result |
| --- | --- | ---: |
| How fast did revenue grow? | (11,556 − 8,880) / 8,880 | 30.14% |
| How much revenue remained after cost of revenues? | 5,555 / 11,556 | 48.07% |
| What was the operating margin? | 1,468 / 11,556 | 12.70% |
| How fast did operating expenses grow? | (4,087 − 3,397) / 3,397 | 20.31% |

The filing rounds revenue growth to 30% and gross margin to 48%. A question asking for the reported rate therefore needs a different answer key from one asking for a calculation using the displayed amounts.

I kept the arithmetic fixed and changed the currency, scale, period or source reference one at a time. Each altered case still passed numerical scoring. Comparing the evidence with the manually checked facts caught all four substitutions for each calculation. This was a single-filing check. Whether the same rules work on another issuer remains open.

### Preparing the first model run

I chose the [32 prompts](prepare.py) by sorting the development IDs by their SHA-256 digests. This makes the selection repeatable without reading answers. I inspected the mix afterwards. Of the 32 reference programs, 13 start with subtraction and 10 with division. A single answer moves the score by 3.125 percentage points. I will use these questions to find integration failures and reserve the full development split for model comparisons.

With [the pinned tokenizer](https://huggingface.co/ibm-granite/granite-4.2-8b/tree/a7042144125ce5ae64f89610e8289647fc000b9a), the prompts used 31,428 tokens in total, ranging from 539 to 1,628. Preparing them from an empty cache produced the same JSONL bytes on this machine. I disabled thinking for the first run because I want to measure how often the model returns an executable program directly.

### Testing the inference client

The full-split scorer treats an absent prediction as a miss. Feeding it 32 perfect predictions would give 32/883. The [client](infer.py) checks the ordered question IDs before sending a request and scores only those 32 rows. A temporary local HTTP server returned the reference program for each prompt. The client recovered 32/32 through the completions endpoint.

I also sent a response that ended at the token limit but contained a complete, correct calculation. The client retained the raw text and counted it as invalid. This conservative rule makes truncation visible when I review the first run. The [HTTP test](test_infer.py) also checks the denominator, token counts and output overwrite protection.

**Open question.** How many of the 32 responses will execute without editing? I will inspect malformed programs and truncated responses before interpreting arithmetic failures. The local server supplied known answers. I have no Granite predictions, GPU measurements or speed estimates yet.

See the [CPU checks](README.md#run-the-finqa-baseline-on-cpu) and [inference instructions](README.md#run-the-32-question-sample) to repeat the checks and run the model.
