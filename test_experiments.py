"""Regression tests for the paired comparison and synthetic training examples."""

import csv
from pathlib import Path
import unittest

from gpu.smoke import example
import prepare
from structured_eval import convert


class ExperimentTests(unittest.TestCase):
    def test_plan(self):
        text = '{"steps":[{"operation":"subtract","left":"54","right":"45"},' \
               '{"operation":"divide","left":"#0","right":"45"}]}'
        self.assertEqual(convert(text, []), "subtract(54, 45), divide(#0, 45)")
        for bad in ('"#1"', '54', '"#0","left":"3"'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                convert(text.replace('"#0"', bad), [])

    def test_published_pairs(self):
        with Path(__file__).with_name("results.csv").open() as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual([r["finqa_id"] for r in pairs], [r["id"] for r in prepare.smoke_rows()])
        for key, correct, executable in [("001", 1, 4), ("003", 5, 15), ("004", 13, 29)]:
            self.assertEqual(sum(r[key] == "correct" for r in pairs), correct)
            self.assertEqual(sum(r[key] in ("correct", "wrong") for r in pairs), executable)
        self.assertEqual(sum(r["004"] == "correct" for r in pairs[8:]), 10)
        self.assertFalse(any(r["003"] == "correct" and r["004"] != "correct" for r in pairs))

    def test_training_labels(self):
        tok = prepare.tokenizer()
        ids, labels = example(tok, 18, 27)
        start = next(i for i, value in enumerate(labels) if value != -100)
        self.assertIn("Revenue rose from 18 to 27", tok.decode(ids[:start]))
        self.assertEqual(labels[start:], ids[start:])
        self.assertEqual(tok.decode(labels[start:-1]), "subtract(27, 18)")
        self.assertEqual(labels[-1], tok.eos_token_id)
