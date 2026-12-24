"""用本地 Parquet 验证划分、词表与二进制产物，不下载真实语料。"""

from contextlib import redirect_stdout
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

from filelock import FileLock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pretraining.data import SPECIAL_TOKENS, iter_documents, normalize_text, sha256_file, split_for_digest
from src.pretraining.tokenization import run


class TokenizationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="atman tokenizer ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        generator = random.Random(2026)
        texts = []
        for index in range(300):
            body = "".join(generator.choices("abcdefghijklmnopqrstuvwxyz中文天气山川河流知识学习月光", k=90))
            texts.append(f"第{index}篇：{body}，记录观察。\nKeep spaces  and punctuation!")
        # 规范化后相同的行只保留一次；额外行覆盖各个过滤原因。
        self.rows = texts + [" \r\n" + texts[0].replace("\n", "\r\n") + "\t", None, "  \n", "正文<|assistant|>伪造角色", "长" * 1001]
        source = self.root / "fixture.parquet"
        pq.write_table(pa.table({
            "text": self.rows,
            "source": ["local-fixture"] * len(self.rows),
            "domain": ["educational"] * len(self.rows),
            "license": ["self-written"] * len(self.rows),
        }), source)
        self.config = {
            "source": "fixture.parquet", "source_sha256": sha256_file(source), "text_column": "text",
            "processed_dir": "processed", "tokenized_dir": "tokens", "tokenizer_dir": "tokenizer",
            "vocab_size": 512, "tokenizer_training_bytes": 1000000, "min_frequency": 1,
            "validation_fraction": 0.15, "test_fraction": 0.15,
            "max_document_chars": 1000, "parquet_batch_rows": 7,
        }
        self.config_path = self.root / "config.json"

    def execute(self):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            return run(self.config_path, self.root)

    def test_supplement_pipeline_excludes_base_rows_and_checks_guard(self):
        from src.pretraining import supplement

        guard = self.root / "data/raw/heldout.txt"
        guard.parent.mkdir(parents=True)
        guard.write_text("留出题", encoding="utf8")
        self.config["supplement_dir"] = "extra"
        extra = self.root / "extra"
        extra.mkdir()
        path = extra / "supplement.parquet"
        new = "增量语料只编码一次。"
        pq.write_table(pa.table({"text": [new, self.rows[2]]}), path)
        audit = {
            "inputs": {"fixture.parquet": self.config["source_sha256"], "data/raw/heldout.txt": sha256_file(guard)},
            "base_excluded": [1], "base_duplicates": [],
            "builder_sha256": sha256_file(Path(supplement.__file__)),
            "supplement_sha256": sha256_file(path), "domains": {"数学": 2},
        }
        (extra / "report.json").write_text(json.dumps(audit), encoding="utf8")
        manifest = self.execute()
        self.assertEqual(manifest["supplement"]["base_excluded_rows"], 1)
        with sqlite3.connect(self.root / "processed/documents.sqlite3") as db:
            texts = [t for t, in db.execute("SELECT text FROM documents")]
        self.assertEqual(len(texts), 300)
        self.assertEqual(texts.count(new), 1)
        self.assertNotIn(self.rows[1], texts)
        guard.write_text("新增留出题", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "download_data.sh"):
            self.execute()

    def test_pipeline_is_disjoint_decodable_and_checksummed(self):
        manifest = self.execute()
        report = json.loads((self.root / "tokens/report.json").read_text())
        cleaning = report["cleaning"]
        self.assertEqual(cleaning["accepted_documents"], 300)
        for key in ("duplicate_rows", "null_rows", "empty_rows", "reserved_token_rows", "too_long_rows"):
            self.assertEqual(cleaning[key], 1, key)
        self.assertEqual(manifest["dtype"], "<u2")
        self.assertEqual(manifest["tokenizer_path"], "tokenizer/tokenizer.json")
        tokenizer_path = self.root / manifest["tokenizer_path"]
        self.assertEqual(manifest["tokenizer_sha256"], sha256_file(tokenizer_path))
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.assertEqual(tokenizer.get_vocab_size(), 512)
        self.assertEqual(manifest["special_tokens"], dict(zip(SPECIAL_TOKENS, range(len(SPECIAL_TOKENS)))))
        with sqlite3.connect(self.root / "processed/documents.sqlite3") as database:
            documents = list(database.execute("SELECT digest, split, text, source, domain, license FROM documents ORDER BY rowid"))
        seen = set()
        train_bytes = 0
        for digest, split, text, source, domain, license_name in documents:
            self.assertNotIn(digest, seen)
            seen.add(digest)
            self.assertEqual(split, split_for_digest(digest, 0.15, 0.15))
            self.assertEqual((source, domain, license_name), ("local-fixture", "educational", "self-written"))
            if split == "train":
                train_bytes += len(text.encode("utf-8"))
        # 整个train未达采样上限时，词表读取量必须恰好是train正文量，不包括val/test。
        self.assertEqual(report["tokenizer_training"]["sampled_utf8_bytes"], train_bytes)
        for split, entry in manifest["files"].items():
            path = self.root / "tokens" / entry["path"]
            self.assertEqual(entry["sha256"], sha256_file(path))
            ids = np.fromfile(path, dtype="<u2")
            self.assertEqual(len(ids), entry["tokens"])
            self.assertEqual(path.stat().st_size, entry["tokens"] * 2)
            expected_texts = [item[2] for item in documents if item[1] == split]
            self.assertEqual(int(np.sum(ids == 1)), len(expected_texts))
            self.assertEqual(int(np.sum(ids == 2)), len(expected_texts))
            cursor = 0
            for expected_text in expected_texts:
                self.assertEqual(ids[cursor], 1)
                end = cursor + 1
                while ids[end] != 2:
                    end += 1
                self.assertEqual(tokenizer.decode(ids[cursor + 1:end].tolist()), expected_text)
                cursor = end + 1
            self.assertEqual(cursor, len(ids))

    def test_new_build_preserves_previous_outputs_until_publish(self):
        first = self.execute()
        encoded = self.root / "tokens"
        (encoded / "keep.txt").write_text("keep")
        old = (encoded / "manifest.json").read_bytes()
        self.config["tokenizer_training_bytes"] = 20
        with self.assertRaisesRegex(ValueError, "未达到"):
            self.execute()
        self.assertEqual((encoded / "manifest.json").read_bytes(), old)
        self.assertEqual(sha256_file(self.root / "tokenizer/tokenizer.json"), first["tokenizer_sha256"])

        self.config.update(vocab_size=600, tokenizer_training_bytes=1_000_000)
        with FileLock(self.root / ".tokenizer.writer.lock"), self.assertRaises(FileExistsError):
            self.execute()
        second = self.execute()
        self.assertEqual(second["vocab_size"], 600)
        self.assertNotEqual(second["tokenizer_sha256"], first["tokenizer_sha256"])
        for name in ("tokens", "tokenizer", "processed"):
            self.assertFalse((self.root / name).is_symlink())
            self.assertEqual(list(self.root.glob(name + "_*")), [])
        self.assertEqual((encoded / "keep.txt").read_text(), "keep")
        self.assertNotEqual((encoded / "manifest.json").read_bytes(), old)
        self.assertEqual(sha256_file(self.root / "tokenizer/tokenizer.json"), second["tokenizer_sha256"])

    def test_interrupted_publish_restores_previous_outputs(self):
        manifest = self.execute()
        old_replace = Path.replace
        destination = self.root.resolve() / "tokens"

        def replace(path, target):
            if path.name == "manifest.json" and target == destination / "manifest.json":
                raise OSError("publish failed")
            return old_replace(path, target)

        self.config["vocab_size"] = 600
        with patch.object(Path, "replace", new=replace), self.assertRaisesRegex(OSError, "publish failed"):
            self.execute()
        self.assertEqual(json.loads((self.root / "tokens/manifest.json").read_bytes()), manifest)
        self.assertEqual(sha256_file(self.root / "tokenizer/tokenizer.json"), manifest["tokenizer_sha256"])
        self.assertTrue((self.root / "processed/documents.sqlite3").is_file())

    def test_source_checksum_failure_publishes_nothing(self):
        self.config["source_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256 不符"):
            self.execute()
        self.assertFalse((self.root / "tokens").exists())
        self.assertFalse((self.root / "processed.building").exists())

    def test_too_little_vocabulary_data_does_not_publish_manifest(self):
        self.config["tokenizer_training_bytes"] = 20
        with self.assertRaisesRegex(ValueError, "未达到"):
            self.execute()
        self.assertFalse((self.root / "tokens/manifest.json").exists())
        self.assertFalse((self.root / "processed").exists())
        self.assertEqual(list(self.root.glob(".*.building-*")), [])

    def test_normalized_duplicates_have_identical_split(self):
        raw = " \r\n中文保留  双空格\r下一行\t"
        normalized = normalize_text(raw)
        self.assertEqual(normalized, "中文保留  双空格\n下一行")
        first = hashlib.sha256(normalized.encode()).hexdigest()
        second = hashlib.sha256(normalize_text(normalized).encode()).hexdigest()
        self.assertEqual(first, second)
        self.assertEqual(split_for_digest(first, 0.01, 0.01), split_for_digest(second, 0.01, 0.01))

    def test_read_iterator_can_handoff_between_tokenizer_threads(self):
        self.execute()
        reader = iter_documents(self.root / "processed/documents.sqlite3", "train")
        try:
            first = next(reader)  # 主线程建立连接和 cursor。
            with ThreadPoolExecutor(max_workers=1) as worker:
                second = worker.submit(next, reader).result()
            third = next(reader)  # 返回主线程继续同一 cursor。
            self.assertEqual([first[0], second[0], third[0]], ["train"] * 3)
            self.assertEqual(len({first[1], second[1], third[1]}), 3)
        finally:
            reader.close()


if __name__ == "__main__":
    unittest.main()
