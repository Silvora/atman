"""专项数量、上游标注与场景对话的回归检查。"""
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from src.alignment.sources.dialogue import daily_dialogues, kbqa_rows
from src.alignment.sft.build_multitask import qualified_rows
from tokenizers import Tokenizer
from tokenizers.models import WordLevel


class CoverageTest(unittest.TestCase):
    def test_admits_unique_rows_past_old_quota(self):
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        def records():
            for i in range(10_002):
                yield {"task": "通知写作", "source": "test", "source_ref": str(i),
                       "messages": [{"role": "user", "content": f"问题{i}"}, {"role": "assistant", "content": "答"}]}
        counts = Counter()
        self.assertEqual(sum(1 for _ in qualified_rows(records(), tokenizer, {"问题0"}, set(), counts)), 10_001)
        self.assertEqual(counts["heldout_prompt"], 1)

    def test_conflicting_triples_are_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "questions.train"
            rows = [("风的故事", "甲出版社"), ("风的故事", "乙出版社"), ("山的故事", "丙出版社")]
            blocks = [f"<triple id={n}>\t{name} ||| 出版社 ||| {answer}\n"
                      f"<question id={n}>\t《{name}》由哪家出版社出版？\n" for n, (name, answer) in enumerate(rows)]
            source.write_text(("=" * 50 + "\n").join(blocks), encoding="utf-8")
            match, = kbqa_rows(source)
            self.assertEqual(match["source_ref"], "2")
            self.assertEqual(match["messages"][-1]["content"], "丙出版社")

    def test_daily_uses_existing_reply_in_its_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "train.txt"
            source.write_text("周末想去哪儿玩？__eou__我们去公园吧。__eou__\t1\n", encoding="utf-8")
            sample, = daily_dialogues(source)
            self.assertEqual(sample["messages"][-1]["content"], "我们去公园吧。")
            self.assertEqual(sample["original_history"], ["周末想去哪儿玩？"])
