"""Run the fixed FinQA sample against a local vLLM completions server."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import finqa
import prepare

SETTINGS = {"temperature": 1.0, "top_p": 0.95, "seed": 42, "max_tokens": 256,
            "add_special_tokens": False}


def run(rows, samples, port, output):
    if [row["id"] for row in rows] != [sample["id"] for sample in samples]:
        raise ValueError("Sample IDs or order changed. Run prepare.py again.")
    predictions = {}
    engine = finqa.executor()
    url = f"http://127.0.0.1:{port}/v1/completions"
    with output.open("x", encoding="utf-8") as log:
        for sample in samples:
            payload = dict(SETTINGS, model=prepare.MODEL, prompt=sample["prompt"])
            request = Request(url, data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
            if result["usage"]["prompt_tokens"] != sample["tokens"]:
                raise ValueError(f"Token count mismatch for {sample['id']}")
            choice, = result["choices"]
            program = choice["text"].strip() if choice["finish_reason"] == "stop" else ""
            predictions[sample["id"]] = program
            record = dict(id=sample["id"], requested_revision=prepare.REVISION,
                          prompt_sha256=hashlib.sha256(sample["prompt"].encode()).hexdigest(),
                          settings=SETTINGS, response=result, program=program)
            print(json.dumps(record), file=log, flush=True)
    return finqa.score(rows, predictions, engine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, default=Path("outputs/granite-smoke.jsonl"))
    args = parser.parse_args()
    path = Path("outputs/finqa-smoke.jsonl")
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    print(json.dumps(run(prepare.smoke_rows(), samples, args.port, args.output)))


if __name__ == "__main__":
    main()
