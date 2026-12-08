import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.alignment.prepare_dpo_expanded import publish


class Tokenizer:
    """每个字符视作一个 token，精确构造上下文临界值。"""

    def encode_batch(self, texts, add_special_tokens=False):
        from types import SimpleNamespace
        return [SimpleNamespace(ids=range(len(text))) for text in texts]


class ExpandedDPOTest(unittest.TestCase):
    def test_keep_all_distinct_pairs_in_same_split_and_filter_context(self):
        def row(question, chosen, rejected, **extra):
            return {"messages": [{"role": "user", "content": question}],
                    "chosen": chosen, "rejected": rejected, **extra}

        records = [
            ("minimind", "1", row("问", "甲", "乙", original_split="train")),
            ("minimind", "2", row("留作验证", "一", "二", original_split="validation")),
            ("coig_p", "3", row("问", "甲", "丙")),
            ("coig_p", "4", row("问", "甲", "乙")),
            ("coig_p", "5", row("问", "乙", "甲")),
            ("coig_p", "6", row("问", "甲", "丁" * 508)),
            ("coig_p", "7", row("评测", "甲", "丁")),
            ("coig_p", "8", row("问", "甲", "丁" * 507)),
        ]
        with TemporaryDirectory() as temp:
            out = Path(temp) / "expanded"
            manifest = publish(records, out, Tokenizer(), {"评测"}, {})
            self.assertEqual(manifest["unique_histories"], {"train": 1, "validation": 1})
            self.assertEqual(manifest["counts"]["train"], 3)
            self.assertEqual(manifest["counts"]["duplicate_or_reversed"], 2)
            self.assertEqual(manifest["counts"]["over_context"], 1)
            self.assertEqual(manifest["counts"]["heldout"], 1)
            self.assertEqual([json.loads(l)["source_ref"] for l in (out/"train.jsonl").read_text().splitlines()],
                             ["1", "3", "8"])
