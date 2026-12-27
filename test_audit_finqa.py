import unittest

from audit_finqa import classify


class AnswerAuditTests(unittest.TestCase):
    def test_display_precision(self):
        self.assertEqual(classify("232", 349.5), "disagreement")
        self.assertEqual(classify("$ 232", 232), "exact")
        self.assertEqual(classify("1.2", 1.249), "rounding_compatible")
        self.assertEqual(classify("1.20", 1.249), "disagreement")

    def test_percent_conventions(self):
        self.assertEqual(classify("9.6%", 0.09562), "percent_fraction")
        self.assertEqual(classify("9.6%", 9.56), "percent_points")
        self.assertEqual(classify("9.6%", 0.0001), "disagreement")
        self.assertEqual(classify("-3.4%", 0.034), "disagreement")

    def test_non_numeric_answers(self):
        self.assertEqual(classify("yes", "yes"), "boolean")
        self.assertEqual(classify("no", "yes"), "disagreement")
        self.assertEqual(classify("", 0), "blank")
        self.assertEqual(classify("$ 2 million", 2), "manual")
