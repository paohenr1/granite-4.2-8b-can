"""Run the fixed FinQA sample on the local Ollama server."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import finqa
import prepare

MODEL = "granite4.2:8b"
OPTIONS = {"seed": 42, "temperature": 1.0, "top_p": 0.95, "num_ctx": 4096,
           "num_predict": 256, "stop": ["<|im_end|>"]}


WORKED = """Translate the financial question into a FinQA calculator program. Output ONE line of calls only. End immediately after the call that answers the question. No prose, comments, assignments, step labels or Markdown.

Each call takes two arguments. Separate arguments and calls with comma-space. Use add, subtract, multiply, divide, exp. Use greater only for a yes/no question. Use numbers without thousands separators. #0 means the first result, #1 the second. Refer only to earlier results.
For table_sum, table_average, table_min or table_max over an entire row, copy the exact row label including spaces, then use none. For individual cells use their numeric values.
Express proportions and relative changes as fractions. Match units before calculating.

Examples:
What share of 480 is 72?
divide(72, 480)
How much did costs change from 83 to 91?
subtract(91, 83)
What was the growth rate from 45 to 54?
subtract(54, 45), divide(#0, 45)
What is the average across the net sales row?
table_average(net sales, none)
What was the difference between the sums of 12 and 8 versus 7 and 6?
add(12, 8), add(7, 6), subtract(#0, #1)

Return only the program for the user's question."""


def api(endpoint, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(f"http://127.0.0.1:11434/api/{endpoint}", data=data,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=1200) as response:
        return json.load(response)


def completion(sample, path, settings):
    prompt = sample["prompt"]
    key = dict(id=sample["id"], prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
               settings=settings)
    if path.exists():
        record = json.loads(path.read_bytes())
        if any(record[field] != value for field, value in key.items()):
            raise ValueError(f"Run settings or input changed for {path}")
        return record["response"]

    if sample["tokens"] + OPTIONS["num_predict"] > OPTIONS["num_ctx"]:
        raise ValueError(f"Prompt too long for {sample['id']}")
    payload = dict(model=MODEL, prompt=prompt, raw=True, stream=False, options=OPTIONS)
    if "format" in settings:
        payload["format"] = settings["format"]
    result = api("generate", payload)
    if not result.get("done") or result.get("done_reason") not in ("stop", "length"):
        raise ValueError(f"Unexpected completion for {sample['id']}")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(key, response=result)) + "\n", encoding="utf-8")
    temp.replace(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worked", action="store_true")
    args = parser.parse_args()
    model = next((m for m in api("tags")["models"] if m["name"] == MODEL), None)
    if model is None:
        raise SystemExit(f"Install the local model with ollama pull {MODEL}")
    settings = dict(model=MODEL, digest=model["digest"], details=model["details"],
                    ollama=api("version")["version"], options=OPTIONS, raw=True)
    print(json.dumps(settings), flush=True)
    rows = prepare.smoke_rows()
    path = Path("outputs/finqa-smoke.jsonl")
    samples = [json.loads(line) for line in path.read_bytes().splitlines()]
    if [row["id"] for row in rows] != [s["id"] for s in samples]:
        raise ValueError("Run prepare.py to regenerate the fixed sample.")
    folder = Path("outputs/ollama-smoke")
    if args.worked:
        tok = prepare.tokenizer()
        for i, (row, original) in enumerate(zip(rows, samples, strict=True), 1):
            saved = json.loads((folder / f"{i:02}.json").read_bytes())
            digest = hashlib.sha256(original["prompt"].encode()).hexdigest()
            if (saved["settings"] != settings or saved["id"] != row["id"]
                    or saved["prompt_sha256"] != digest or prepare.prepare(row, tok) != original):
                raise ValueError(f"Baseline mismatch at question {i}")
        samples = [prepare.prepare(row, tok, WORKED) for row in rows]
        folder = Path("outputs/ollama-003")
    folder.mkdir(exist_ok=True)
    engine = finqa.executor()
    predictions = {}
    for i, (row, sample) in enumerate(zip(rows, samples, strict=True), 1):
        result = completion(sample, folder / f"{i:02}.json", settings)
        program = result["response"].strip() if result["done_reason"] == "stop" else ""
        predictions[row["id"]] = program
        score = finqa.score([row], {row["id"]: program}, engine)
        status = "invalid" if score["invalid"] else "correct" if score["correct"] else "wrong"
        print(f"{i}/{len(rows)} {status} {result['prompt_eval_count']} input tokens, "
              f"{result['eval_count']} output, {result['total_duration']/1e9:.1f}s", flush=True)
    summary = finqa.score(rows, predictions, engine)
    (folder / "scores.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
