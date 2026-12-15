import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.alignment.dpo.expanded import publish
from src.alignment.dpo.shared import explicit_replacement, public_task, select_pairs, validation_histories


class Tokenizer:
    """每个字符视作一个 token，精确构造上下文临界值。"""

    def encode_batch(self, texts, add_special_tokens=False):
        from types import SimpleNamespace
        return [SimpleNamespace(ids=range(len(text))) for text in texts]


class ExpandedDPOTest(unittest.TestCase):
    def test_shared_accepts_public_labels_and_rejects_conflicts(self):
        row = {"source": "coig_p", "source_ref": "shard:0:row:1:chat",
               "messages": [{"role": "user", "content": "如何让书桌保持整洁？"}],
               "chosen": "每天收好书桌上的杂物，书籍按类别放回书架。",
               "rejected": "书桌是一个放东西的地方。"}
        self.assertTrue(public_task(row))
        self.assertIsNone(public_task({**row, "source": "hh_rlhf_cn_helpful"}))
        self.assertIsNone(public_task({**row, "messages": [{"role": "user", "content": "鱼的鳞片有什么用？"}]}))
        self.assertIsNone(public_task({**row, "chosen": row["chosen"] + "计算结果为 3+5=9。"}))
        reverse = {**row, "chosen": row["rejected"], "rejected": row["chosen"]}
        excluded = defaultdict(Counter)
        pairs = [("validation", row), ("train", row)]
        self.assertEqual(select_pairs(pairs, excluded), [row])
        self.assertEqual(len(validation_histories(pairs)), 1)
        self.assertEqual(select_pairs([*pairs, ("train", reverse)], excluded), [])

    def test_explicit_edit_requires_precise_replacement(self):
        row = {"messages": [{"role": "user", "content": "把“上周”改成“本周”。其余内容保留，给我改完的整句。"}],
               "chosen": "本周发布。", "rejected": "上周发布。"}
        self.assertTrue(explicit_replacement(row))
        self.assertFalse(explicit_replacement({**row, "chosen": "本周发布！"}))
        self.assertFalse(explicit_replacement({**row, "rejected": "上周发布。上周发布。"}))

    def test_one_identifier_variant_per_record_and_linked_validation(self):
        def variant(source, question):
            return {"source": source, "source_ref": "record:1", "group": "table:1",
                    "negative_type": "wrong_identifier", "chosen": "0123", "rejected": "7890",
                    "messages": [{"role": "user", "content": question}]}

        candidates = [("train", variant("records", "请给出第一栏。")),
                      ("validation", variant("records", "只写第一栏的四位编号。")),
                      ("train", variant("annotations", "请抄写表中第一栏数字。"))]
        self.assertEqual(len(validation_histories(candidates)), 3)
        excluded = defaultdict(Counter)
        selected = select_pairs(candidates, excluded)
        self.assertEqual(len(selected), 2)
        self.assertEqual(excluded["records"]["alternative"], 1)
        self.assertCountEqual(selected, select_pairs(reversed(candidates), defaultdict(Counter)))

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
