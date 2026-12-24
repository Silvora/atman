"""用小数据验证中文增量去重、留出隔离和分词入口。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sqlite3
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from src.pretraining.data import iter_documents, mixed_records, sha256_file
from src.pretraining import supplement as zh
from src.pretraining.tokenization import audited_supplement


class SupplementTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.binary = self.root / "base.bin"
        self.base = "这是第一篇正文，已存在于主库。"
        self.binary.write_bytes(zh.fingerprint(zh.canonical(self.base)) + bytes(48))
        self.guard = zh.Guard(["这个非常长的题目来自验证集绝对不能进入训练集", "苹果有几个？"])

    def test_reject_variants_before_split(self):
        index = zh.Index(self.binary)
        self.assertEqual(index.check("这是第一篇正文 已存在于主库！", "", self.guard), "base_duplicate")
        self.assertEqual(index.check("提示：这个非常长的题目来自验证集绝对不能进入训练集。答案省略", "", self.guard), "heldout")
        self.assertEqual(index.check("苹果有几个？两个", "苹果有几个？", self.guard), "heldout")
        q = "班上女生有十二名男生有18名请问所有学生共有多少人？"
        self.assertIsNone(index.check(q + "三十人", q, self.guard))
        self.assertEqual(index.check(q + "另一种解法", q, self.guard), "duplicate")
        variant = q.replace("18", "１９")
        self.assertEqual(index.check(variant + "三十一人", variant, self.guard), "template")
        self.assertNotEqual(zh.canonical("1-2"), zh.canonical("1+2"))

    def test_heldout_numbers_changed_in_multiline_question(self):
        raw = self.root / "data/raw"
        raw.mkdir(parents=True)
        prompt = "班上女生有十二名，男生有18名。\n请问所有学生共有多少人？"
        questions = [prompt, "一辆汽车正在向南行驶，时速有多少？"]
        rows = [dict(query=q, response="解答") for q in questions]
        (raw / "cmid_zh.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
        table = pa.table({"text": [q + "\n\n解答" for q in questions]})
        pq.write_table(table, self.root / "screened.parquet")
        report = {"counts": {"cmid": {"accepted": 2}}, "domains": {"数学": 2}}
        with patch.object(zh, "heldout", return_value=[prompt.replace("18", "25")]):
            zh.remove_heldout_templates(self.root, self.root, report)
        result = pq.read_table(self.root / "supplement.parquet")
        self.assertEqual(result.to_pylist(), table.slice(1).to_pylist())
        self.assertEqual(report["counts"]["cmid"], {"accepted": 1, "heldout_template": 1})
        self.assertEqual(report["domains"]["数学"], 1)

    def test_shared_sentences_and_arithmetic(self):
        index = zh.Index(self.binary)
        text = "大气的组成会随高度而改变" * 4 + "。" + "温度和湿度也会发生变化" * 5
        self.assertIsNone(index.check(text, "", self.guard))
        self.assertEqual(index.check("新标题\n" + text, "", self.guard), "shared_sentences")
        self.assertTrue(zh.incorrect_equation(r"$$3 \times 7 = 22$$"))
        self.assertFalse(zh.incorrect_equation("0.1 + 0.2 = 0.3"))
        self.assertFalse(zh.incorrect_equation("3 + 5 + 7 = 15"))

    def test_source_priority_and_mixing(self):
        first = self.binary.read_bytes()
        other = zh.fingerprint("第二篇")
        self.binary.write_bytes(first * 2 + (other + bytes(48)) * 2)
        (self.root / "blocked.json").write_text(json.dumps([other.hex()]))
        self.assertEqual(zh.base_exclusions(self.root), ([2, 3], [1]))
        main, extra = self.root / "base.parquet", self.root / "extra.parquet"
        pq.write_table(pa.table({"text": ["a", "a", "x", "x", "b"]}), main)
        pq.write_table(pa.table({"text": ["c", "d", "e"]}), extra)
        config = {"text_column": "text", "parquet_batch_rows": 2}
        def read():
            return [r["text"] for r in mixed_records(main, config, extra, {1, 2, 3})]
        self.assertEqual(read(), read())
        self.assertCountEqual(read(), list("abcde"))

    def test_sampling_ignores_input_order_and_nontrain(self):
        db = self.root / "db"
        with sqlite3.connect(db) as conn:
            conn.execute("CREATE TABLE documents(digest TEXT PRIMARY KEY, split TEXT, text TEXT)")
            conn.executemany("INSERT INTO documents VALUES(?,?,?)",
                             [("d","train","first"), ("b","test","hidden"), ("c","train","last")])
        self.assertEqual(list(iter_documents(db, "train", sample=True)), [("train", "last"), ("train", "first")])

    def test_stale_data_rejected(self):
        config = {"source": "base", "supplement_dir": "."}
        file = self.root / "supplement.parquet"
        file.write_bytes(b"example")
        report = dict(inputs={"base":"sha"}, supplement_sha256=sha256_file(file),
                      builder_sha256=sha256_file(Path(zh.__file__)), domains={}, base_excluded=[1], base_duplicates=[2])
        (self.root / "report.json").write_text(json.dumps(report))
        self.assertEqual(audited_supplement(self.root, config, "sha")[1], {1, 2})
        file.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            audited_supplement(self.root, config, "sha")
