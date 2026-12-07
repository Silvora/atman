"""检查专项样本的最后一轮监督和长回答的窗口边界。"""

from pathlib import Path
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.alignment.targeted_data import load_targeted
from src.pretraining.data import SPECIAL_TOKENS


class TargetedDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "test.parquet"
        self.tokenizer = Path(temp.name) / "tokenizer.json"
        self.ids = {w: i for i, w in enumerate([*SPECIAL_TOKENS, "one", "old", "two", "new", "last"])}
        tokenizer = Tokenizer(models.WordLevel(self.ids, unk_token="<|unk|>"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer.add_special_tokens(SPECIAL_TOKENS)
        tokenizer.save(str(self.tokenizer))

    def write(self, dialogues):
        rows = [[{"role": r, "content": text} for r, text in dialogue] for dialogue in dialogues]
        pq.write_table(pa.table({"messages": rows}), self.source)

    def test_last_answer_only(self):
        self.write([[("user", "one"), ("assistant", "old"), ("user", "two"), ("assistant", "new last")]])
        (inputs, labels), = load_targeted(self.source, self.tokenizer, 32)
        self.assertIn(self.ids["old"], inputs.tolist())
        self.assertEqual(inputs[labels != -100].tolist(), [self.ids[w] for w in ["<|assistant|>", "new", "last"]])
        self.assertEqual(labels[labels != -100].tolist(), [self.ids[w] for w in ["new", "last", "<|end|>"]])

    def test_windows_cover_entire_final_answer(self):
        self.write([[("user", "one"), ("assistant", "old " * 50), ("user", "two"),
                     ("assistant", "new " * 55 + "last")]])
        windows = load_targeted(self.source, self.tokenizer, 8)
        self.assertGreater(len(windows), 1)
        targets = []
        for inputs, labels in windows:
            self.assertEqual(inputs.shape, labels.shape)
            self.assertLessEqual(len(labels), 8)
            targets.extend(labels[labels != -100].tolist())
        self.assertEqual(targets, [self.ids["new"]] * 55 + [self.ids["last"], self.ids["<|end|>"]])

    def test_incomplete_row_is_reported(self):
        valid = [("user", "one"), ("assistant", "old")]
        for invalid in (valid + [("user", "two")], valid + [("assistant", "")], [("assistant", "old")]):
            with self.subTest(invalid=invalid):
                self.write([valid, invalid])
                with self.assertRaisesRegex(ValueError, "第 2 条"):
                    load_targeted(self.source, self.tokenizer, 32)


if __name__ == "__main__":
    unittest.main()
