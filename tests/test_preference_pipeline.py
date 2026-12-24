"""仅用小型固定样本验证对齐数据流程，不依赖已训练模型或下载。"""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.alignment.dpo import shared, verified
from src.alignment.dpo.train import category_weights
from src.alignment.sources.structured import record_bucket
from src.pretraining.supplement import Guard, DIGITS, canonical


class PreferenceTests(unittest.TestCase):
    def test_numeric_direction(self):
        row = dict(messages=[dict(role="user", content="计算0.1+0.2")], chosen="0.3", rejected="0.2")
        self.assertTrue(verified.numeric_preference(row))
        self.assertFalse(verified.numeric_preference(dict(row, rejected="0.30")))
        self.assertFalse(verified.numeric_preference(dict(row, chosen="0.2", rejected="0.3")))
        self.assertFalse(verified.numeric_preference(dict(row, chosen="大约0.3")))
        row["messages"][0]["content"] = "计算1/0"
        self.assertFalse(verified.numeric_preference(row))

    def test_capped_weights_do_not_duplicate_samples(self):
        self.assertEqual(sum(verified.TARGETS.values()), 100)
        weights = category_weights(["阅读理解"] * 100 + ["数学计算"])
        self.assertEqual(len(weights), 101)
        self.assertAlmostEqual(float(weights.mean()), 1, places=5)
        self.assertEqual(weights[-1], 3)
        self.assertEqual(category_weights([None, None]).tolist(), [1, 1])
        with self.assertRaises(ValueError):
            category_weights(["错误分类"])

    def test_logic_excludes_eval_context_and_duplicates(self):
        with TemporaryDirectory() as directory:
            raw = Path(directory)
            def example(ctx):
                return f"b\n{ctx}\n选哪个？\nA.甲\nB.乙\nC.丙\nD.丁"
            for split in ("eval", "test"):
                (raw / f"logiqa_{split}.txt").write_text(example("留出题干"), encoding="utf8")
            (raw / "logiqa_train.txt").write_text("\n\n".join(map(example, ["留出题干", "训练题干", "训练题干"])), encoding="utf8")
            row, = verified.logic_rows(raw)
            self.assertEqual(row["chosen"], "B")
            self.assertIn(row["rejected"], "ACD")
            self.assertNotIn("留出题干", row["messages"][0]["content"])

    def test_missing_and_supported_facts_have_the_same_format(self):
        facts = [(str(i), f"图书{i:03}", "作者", f"图书{i:03}是谁写的？", f"作家{i:03}") for i in range(80)]
        with patch.object(verified, "kbqa_facts", return_value=facts):
            rows = list(verified.fact_rows(Path(".")))
        self.assertEqual(len(rows), 80)
        self.assertIn("不确定性与澄清", {r["task"] for r in rows})
        for row in rows:
            self.assertEqual(len(row["evidence_refs"]), 2)
            self.assertEqual(row["messages"][0]["content"].count("｜"), 4)
            self.assertEqual(row["chosen"] == "未提供", row["source_ref"] not in row["evidence_refs"])
            self.assertNotEqual(row["chosen"], row["rejected"])

    def test_guard_prevents_wrapped_questions_and_template_reuse(self):
        question = "小明带了16个苹果，给同学5个后还剩多少个苹果？"
        guard = Guard([question])
        rows = [verified.pair("math23k", i, str(i), "数学计算", "计算：" + q, "11", "16", "operand", q)
                for i, q in enumerate((question, question.replace("16", "26"), "求九减二的结果"))]
        exclusions = defaultdict(Counter)
        screened = list(shared.screened_rows(rows, set(), set(), exclusions, guard,
                                              {DIGITS.sub("@", canonical(question))}))
        self.assertEqual(len(screened), 1)
        self.assertEqual(exclusions["math23k"], {"heldout": 1, "heldout_template": 1})

    def test_record_partition_and_no_mandatory_error_files(self):
        rows = [verified.pair("annotated_table", i, f"tableqa:{i}", "字段提取",
                              f"请写第{i}栏。", "120", "321", "field", "摘录")
                for i in range(500)]
        screened = list(shared.screened_rows(rows, set(), set(), defaultdict(Counter), Guard([]), set()))
        self.assertEqual({split for split, _ in screened}, {"train", "validation"})
        for split, row in screened:
            bucket = record_bucket(row["group"])
            self.assertIn(bucket, range(4, 6) if split == "validation" else range(6, 30))
        with TemporaryDirectory() as directory, patch.object(shared, "RAW", Path(directory)):
            self.assertEqual(list(shared.verified_errors()), [])


if __name__ == "__main__":
    unittest.main()
