import unittest

from src.alignment.sources.math import checked_row, equation_value


class Math23KTests(unittest.TestCase):
    def test_exact_decimal_expressions_and_provenance(self):
        sample = {"id": "2", "original_text": "三个杯子每个0.1元，一共多少元？", "ans": "0.3",
                  "equation": "x=0.1*[2+1]"}
        row = checked_row(sample)
        self.assertEqual(row["messages"][-1]["content"], "0.3")
        self.assertEqual(row["source_ref"], "math23k_train.json#id=2")
        self.assertTrue(row["messages"][0]["content"].startswith(sample["original_text"]))
        self.assertIsNone(checked_row({**sample, "ans": "0.4"}))
        self.assertIsNone(checked_row({**sample, "original_text": "按下图，求甲杯价格。"}))
        self.assertIsNone(checked_row({**sample, "equation": "x=1/(1-1)"}))

    def test_only_four_operations_accepted(self):
        self.assertEqual(equation_value("x=(11-1)*2"), 20)
        for eq in ("x=11**2", "x=10//3", "x=abs(-2)", "x=1%2"):
            with self.subTest(equation=eq), self.assertRaises(ValueError):
                equation_value(eq)
