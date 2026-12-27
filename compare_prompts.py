"""Compare paired Ollama responses from the two fixed prompt conditions."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import finqa
import prepare
from ollama_eval import WORKED


def outcome(row, response, engine):
    if response["done_reason"] == "length":
        return "truncated"
    result = finqa.score([row], {row["id"]: response["response"].strip()}, engine)
    if result["invalid"]:
        return "invalid"
    return "correct" if result["correct"] else "wrong"


def report(pairs):
    lines = ["### Paired results for Experiment 003", "",
             "| Outcome | 001 - Original | 003 - Worked examples |",
             "| --- | ---: | ---: |"]
    original, worked = [Counter(pair[name] for pair in pairs) for name in ("smoke", "003")]
    for label, key in [("Correct", "correct"), ("Executable but wrong", "wrong"),
                       ("Invalid after normal stop", "invalid"), ("Truncated", "truncated")]:
        lines.append(f"| {label} | {original[key]} | {worked[key]} |")
    total = len(pairs)
    wins = sum(p["smoke"] != "correct" and p["003"] == "correct" for p in pairs)
    losses = sum(p["smoke"] == "correct" and p["003"] != "correct" for p in pairs)
    lines += ["", f"Execution accuracy changed from {original['correct']/total:.3%} to "
              f"{worked['correct']/total:.3%} ({(wins-losses)*100/total:+.3f} percentage points). "
              f"The revised prompt gained {wins} correct answers and lost {losses}. "
              f"Executable programs accounted for {original['correct']+original['wrong']}/{total} "
              f"original responses and {worked['correct']+worked['wrong']}/{total} revised responses.",
              "", "The comparison holds decoding settings fixed. Instructions and examples changed together, "
              "so their individual effects remain unresolved. This sample informed the revision.",
              "", "Run `python ollama_eval.py --worked` after the original run, then "
              "`python compare_prompts.py` to verify both sets of prompts and score the saved pairs."]
    return "\n".join(lines)


def main():
    engine = finqa.executor()
    tok = prepare.tokenizer()
    counts = Counter()
    pairs = []
    for i, row in enumerate(prepare.smoke_rows(), 1):
        pair = {"id": row["id"]}
        for name, instructions in [("smoke", prepare.INSTRUCTIONS), ("003", WORKED)]:
            path = Path(f"outputs/ollama-{name}/{i:02}.json")
            record = json.loads(path.read_bytes())
            response = record["response"]
            sample = prepare.prepare(row, tok, instructions)
            digest = hashlib.sha256(sample["prompt"].encode()).hexdigest()
            if (row["id"] != record["id"] or digest != record["prompt_sha256"]
                    or sample["tokens"] != response["prompt_eval_count"]):
                raise ValueError(f"Input mismatch in {path}")
            if name == "smoke":
                settings = record["settings"]
            elif settings != record["settings"]:
                raise ValueError(f"Settings mismatch in {path}")
            pair[name] = outcome(row, response, engine)
        pairs.append(pair)
        counts[pair["smoke"], pair["003"]] += 1
    Path("outputs/ollama-003/pairs.json").write_text(json.dumps(pairs, indent=2), encoding="utf8")
    summary = report(pairs)
    print(summary)
    Path("outputs/ollama-003/report.md").write_text(summary, encoding="utf8")
    for transition, count in sorted(counts.items()):
        print(*transition, count)


if __name__ == "__main__":
    main()
