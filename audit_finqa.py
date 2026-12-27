"""Audit FinQA development labels without modifying the scorer or dataset."""

from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re

import finqa


def classify(answer, target):
    text = answer.strip().removesuffix(r"\n").strip().removeprefix("$").strip()
    if not text:
        return "blank"
    if isinstance(target, str):
        return "boolean" if text.lower() == target else "disagreement"
    if not re.fullmatch(r"-?(?:\d+|\d*\.\d+)%?", text):
        return "manual"
    written = Decimal(text.removesuffix("%"))
    value = Decimal(str(target))
    half_unit = Decimal(1).scaleb(written.as_tuple().exponent) / 2
    if text.endswith("%"):
        if abs(written - value * 100) <= half_unit + Decimal("0.0005"):
            return "percent_fraction"
        if abs(written - value) <= half_unit + Decimal("0.000005"):
            return "percent_points"
    elif written == value:
        return "exact"
    elif abs(written - value) <= half_unit + Decimal("0.000005"):
        return "rounding_compatible"
    return "disagreement"


def main():
    rows = finqa.development_rows()
    engine = finqa.executor()
    records = []
    for row in rows:
        qa = row["qa"]
        tokens = engine["program_tokenization"](qa["program"])
        failed, actual = engine["eval_program"](tokens, row["table"])
        records.append(dict(id=row["id"], written=qa["answer"], target=qa["exe_ans"],
                            replay_ok=not failed and actual == qa["exe_ans"],
                            category=classify(qa["answer"], qa["exe_ans"])))
    summary = dict(total=len(records), unique_ids=len({r["id"] for r in records}),
                   replay_matches=sum(r["replay_ok"] for r in records),
                   categories=Counter(r["category"] for r in records))
    out = Path("outputs/finqa-audit.json")
    out.write_text(json.dumps(dict(summary=summary, records=records), indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
