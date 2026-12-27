"""Evaluate paired FinQA questions using Ollama JSON schema decoding."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import finqa
import prepare
from compare_prompts import outcome
from ollama_eval import api, completion, MODEL, OPTIONS, WORKED

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "outputs/ollama-004"
OPS = "add subtract multiply divide exp greater table_sum table_min table_max table_average".split()
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["steps"],
    "properties": {"steps": {
        "type": "array", "minItems": 1, "maxItems": 8,
        "items": {
            "type": "object", "additionalProperties": False,
            "required": ["operation", "left", "right"],
            "properties": {"operation": {"type": "string", "enum": OPS},
                           "left": {"type": "string"}, "right": {"type": "string"}},
        },
    }},
}
PROMPT = """Translate the financial question into a calculator program. Return only a JSON object with a steps array. Each step has operation, left and right string fields. End after the step that answers the question.
Use add, subtract, multiply, divide, exp. Use greater only for yes/no questions. Use numbers without thousands separators. #0 means the first result, #1 the second. The first step must use literal values. Refer only to earlier results.
For table_sum, table_average, table_min or table_max over an entire row, copy the exact row label including spaces into left and use "none" for right. For individual cells use their numeric values.
Express proportions and relative changes as fractions. Match units before calculating.

What share of 480 is 72?
{"steps":[{"operation":"divide","left":"72","right":"480"}]}
How much did costs change from 83 to 91?
{"steps":[{"operation":"subtract","left":"91","right":"83"}]}
What was the growth rate from 45 to 54?
{"steps":[{"operation":"subtract","left":"54","right":"45"},{"operation":"divide","left":"#0","right":"45"}]}
What is the average across the net sales row?
{"steps":[{"operation":"table_average","left":"net sales","right":"none"}]}
What was the difference between the sums of 12 and 8 versus 7 and 6?
{"steps":[{"operation":"add","left":"12","right":"8"},{"operation":"add","left":"7","right":"6"},{"operation":"subtract","left":"#0","right":"#1"}]}"""


def convert(text, table):
    plan = json.loads(text, object_pairs_hook=finqa.unique_pairs)
    if not isinstance(plan, dict) or set(plan) != {"steps"}:
        raise ValueError("plan fields")
    steps = plan["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
        raise ValueError("step count")
    calls = []
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"operation", "left", "right"}:
            raise ValueError("step fields")
        if not all(isinstance(x, str) for x in step.values()):
            raise ValueError("step types")
        op, a, b = (step[k] for k in ("operation", "left", "right"))
        if op not in OPS:
            raise ValueError("operation")
        if op.startswith("table_"):
            if a not in [row[0] for row in table] or b != "none":
                raise ValueError("table arguments")
        else:
            for arg in (a, b):
                if re.fullmatch(r"#\d+", arg):
                    if int(arg[1:]) >= len(calls):
                        raise ValueError("forward reference")
                elif not re.fullmatch(r"-?\d+(?:\.\d+)?%?|const_(?:m1|\d+(?:\.\d+)?)", arg):
                    raise ValueError("operand")
        calls.append(f"{op}({a}, {b})")
    return ", ".join(calls)


def report(pairs, title):
    counts = [Counter(p[key] for p in pairs) for key in ("001", "003", "004")]
    lines = [title, "", "| Outcome | 001 | 003 | 004 |",
             "| --- | ---: | ---: | ---: |"]
    for label, keys in [("Correct", ["correct"]), ("Executable", ["correct", "wrong"]),
                        ("Executable but wrong", ["wrong"]), ("Conversion failed", ["conversion"]),
                        ("Invalid program", ["invalid"]), ("Truncated", ["truncated"])]:
        values = [sum(c[k] for k in keys) for c in counts]
        lines.append("| " + label + " | " + " | ".join(map(str, values)) + " |")
    lines += ["", f"Accuracy on {len(pairs)} questions (001, 003, 004) was " +
              ", ".join(f"{c['correct']/len(pairs):.1%}" for c in counts) + "."]
    for key in ("001", "003"):
        wins = sum(p[key] != "correct" and p["004"] == "correct" for p in pairs)
        losses = sum(p[key] == "correct" and p["004"] != "correct" for p in pairs)
        lines.append(f"Compared with {key}, 004 gained {wins} correct and lost {losses}.")
    lines += ["", "Conversion failures count as misses. "
              "The format instructions and decoding constraint changed together, so this screen cannot isolate their effects."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extend", action="store_true")
    extend = parser.parse_args().extend
    dest = ROOT / "outputs/ollama-004b" if extend else DEST
    dest.mkdir(exist_ok=True)
    rows = prepare.smoke_rows()[:32 if extend else 8]
    tok, engine = prepare.tokenizer(), finqa.executor()
    pairs = []
    model = next(m for m in api("tags")["models"] if m["name"] == MODEL)
    settings = dict(model=MODEL, digest=model["digest"], details=model["details"],
                    ollama=api("version")["version"], options=OPTIONS, raw=True)
    for i, row in enumerate(rows, 1):
        pair = {"id": row["id"]}
        for key, folder, instructions in [("001", "smoke", prepare.INSTRUCTIONS), ("003", "003", WORKED)]:
            prior = json.loads((ROOT / f"outputs/ollama-{folder}/{i:02}.json").read_bytes())
            prompt = prepare.prepare(row, tok, instructions)["prompt"]
            if (prior["id"] != row["id"] or prior["settings"] != settings
                    or hashlib.sha256(prompt.encode()).hexdigest() != prior["prompt_sha256"]):
                raise ValueError(f"Baseline mismatch at {key}/{i}")
            pair[key] = outcome(row, prior["response"], engine)
        sample = prepare.prepare(row, tok, PROMPT)
        print(f"Running {i}/{len(rows)}   001: {pair['001']}   003: {pair['003']}", flush=True)
        path = (DEST if i <= 8 else dest) / f"{i:02}.json"
        if extend and i <= 8 and not path.exists():
            raise FileNotFoundError(path)
        res = completion(sample, path, dict(settings, format=SCHEMA))
        if res["prompt_eval_count"] != sample["tokens"]:
            raise ValueError("Prompt token count mismatch")
        if res["done_reason"] == "length":
            pair["004"] = "truncated"
        else:
            try:
                pair["program"] = convert(res["response"], row["table"])
            except (ValueError, KeyError, TypeError) as error:
                pair.update({"004": "conversion", "reason": str(error)})
            else:
                pair["004"] = outcome(row, dict(res, response=pair["program"]), engine)
        pairs.append(pair)
        print(f"Finished {i}/{len(rows)}   004: {pair['004']}", flush=True)
        (dest / "pairs.json").write_text(json.dumps(pairs, indent=2), encoding="utf8")
    if extend:
        summary = report(pairs[8:], "### Experiment 004B results (questions 9-32)")
        summary += "\n\n" + report(pairs, "### Combined comparison (questions 1-32)")
    else:
        summary = report(pairs, "### Experiment 004 results")
    (dest / "report.md").write_text(summary, encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
