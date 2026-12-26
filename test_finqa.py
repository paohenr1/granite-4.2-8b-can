import unittest

from finqa import difference, executor, score


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = executor()

    def test_operand_order_and_denominator(self):
        rows = [{"id": key, "qa": {"exe_ans": 3}, "table": []} for key in "abcd"]
        predictions = {"a": "subtract(7, 4)", "b": "subtract(4, 7)", "c": "divide(3, 0)"}
        self.assertEqual(score(rows, predictions, self.upstream), {
            "correct": 1, "invalid": 1, "missing": 1, "total": 4, "execution_accuracy": 0.25,
        })

    def test_table_and_multistep_programs(self):
        table = [["year", "2025", "2024"], ["sales", "$1,250", "1,000"]]
        programs = {
            "delta": difference(table),
            "growth": "subtract(1250, 1000), divide(#0, 1000)",
            "mean": "table_average(sales, none)",
        }
        rows = [{"id": key, "table": table, "qa": {"exe_ans": answer}}
                for key, answer in {"delta": 250, "growth": 0.25, "mean": 1125}.items()]
        self.assertEqual(score(rows, programs, self.upstream)["correct"], 3)

    def test_malformed_program(self):
        rows = [{"id": "x", "table": [], "qa": {"exe_ans": 3}}]
        for text in ["", "add(1, 2), garbage", "divide(#0, 1)", "unknown(1, 2)"]:
            with self.subTest(text=text):
                self.assertEqual(score(rows, {"x": text}, self.upstream)["invalid"], 1)

    def test_unknown_id(self):
        with self.assertRaisesRegex(ValueError, "Unknown question ID"):
            score([{"id": "a"}], {"b": "add(1, 2)"}, self.upstream)
