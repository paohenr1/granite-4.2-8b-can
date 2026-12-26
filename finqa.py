"""CPU execution accuracy for the FinQA development split."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "0f16e2867befa6840783e58be38c9efb9229d742"


def artifact(url, path, digest):
    if path.exists():
        data = path.read_bytes()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response:
            data = response.read()

    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch. Remove {path} and retry.")
    if not path.exists():
        path.write_bytes(data)
    return data


def finqa_file(source, digest):
    url = f"https://raw.githubusercontent.com/czyssrs/FinQA/{REVISION}/{source}"
    return artifact(url, Path("outputs") / source, digest)


def executor():
    source = finqa_file(
        "code/evaluate/evaluate.py",
        "845cd131cab843eceff256cf6d392978cc470a7da4a80107beb56027fdca5c13",
    )
    scope = {"__name__": "finqa_upstream"}
    exec(compile(source, "evaluate.py", "exec"), scope)
    return scope


def difference(table):
    for row in table[1:]:
        if len(row) < 3:
            continue
        try:
            left, right = (float(cell.replace(",", "").strip("$ ")) for cell in row[1:3])
        except ValueError:
            continue
        return f"subtract({left}, {right})"
    return None


def score(rows, predictions, upstream):
    unknown = predictions.keys() - {row["id"] for row in rows}
    if unknown:
        raise ValueError(f"Unknown question ID: {min(unknown)}")
    correct = invalid = missing = 0
    for row in rows:
        if row["id"] not in predictions:
            missing += 1
            continue
        program = predictions[row["id"]]
        tokens = upstream["program_tokenization"](program)
        if not program or len(tokens) % 4 != 1:
            invalid += 1
            continue
        failed, answer = upstream["eval_program"](tokens, row["table"])
        if failed:
            invalid += 1
        elif answer == row["qa"]["exe_ans"]:
            correct += 1
    return dict(total=len(rows), correct=correct, invalid=invalid, missing=missing,
                execution_accuracy=correct / len(rows))


def unique_pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate prediction ID")
    return result


def development_rows():
    return json.loads(finqa_file(
        "dataset/dev.json",
        "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predictions", type=Path)
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    rows = development_rows()
    if args.predictions:
        predictions = json.loads(args.predictions.read_bytes(), object_pairs_hook=unique_pairs)
        if not isinstance(predictions, dict) or not all(isinstance(p, str) for p in predictions.values()):
            parser.error("Expected a JSON object mapping question IDs to program strings")
        name = "predictions"
    elif args.replay:
        predictions = {r["id"]: r["qa"]["program"] for r in rows}
        name = "reference replay"
    else:
        predictions = {}
        for row in rows:
            program = difference(row["table"])
            if program:
                predictions[row["id"]] = program
        name = "table difference"
    print(json.dumps({"mode": name, **score(rows, predictions, executor())}))


if __name__ == "__main__":
    main()
