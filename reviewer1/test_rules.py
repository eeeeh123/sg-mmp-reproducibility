"""Synthetic parser regressions. No model or archive required."""
import unittest
from report import parse


class Rules(unittest.TestCase):
    def test_continuation(self):
        pred, flags = parse("5 + 3 = 8. #### 8\nQuestion: buy 91 for 45\n#### 46")
        self.assertEqual(set(pred.values()), {"8"})
        self.assertTrue(flags["next_question"])

    def test_explanation(self):
        pred, _ = parse("The answer is 12 because we have 3 groups of 4.")
        self.assertEqual(pred["cue"], "12")
        self.assertEqual(pred["flex"], "4")
        self.assertIsNone(pred["strict"])

    def test_delimiters(self):
        pred, _ = parse("#### -1,200.50 then #### 3")
        self.assertEqual(pred["hybrid"], "-1200.50")
        self.assertEqual(pred["flex"], "3")

    def test_missing(self):
        pred, flags = parse("#### unknown\nQuestion: 300")
        self.assertTrue(flags["malformed"] and flags["missing"])
        self.assertIsNone(pred["flex"])


if __name__=="__main__":
    unittest.main()
