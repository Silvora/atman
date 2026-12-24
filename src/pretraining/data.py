"""流式读取、基础清洗与稳定划分；大型中间文本保存在 SQLite 中。"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from typing import Iterator

import pyarrow as pa
import pyarrow.parquet as pq


SPECIAL_TOKENS = [
    "<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>",
    "<|user|>", "<|assistant|>", "<|end|>", "<|tool|>", "<think>", "</think>",
]
SPLITS = ("train", "validation", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    """只统一换行并去除首尾空白；保留正文中的大小写、空格和标点。"""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def split_for_digest(digest: str, validation_fraction: float, test_fraction: float) -> str:
    # 同一规范化文本始终属于同一集合，与输入顺序无关。
    bucket = int(digest[:16], 16) / 2**64
    if bucket < test_fraction:
        return "test"
    if bucket < test_fraction + validation_fraction:
        return "validation"
    return "train"


def iter_parquet_records(path: Path, column: str, batch_rows: int) -> Iterator[dict]:
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    if column not in schema.names:
        raise ValueError(f"Parquet 缺少正文列 {column!r}，实际列：{schema.names}")
    kind = schema.field(column).type
    if not (pa.types.is_string(kind) or pa.types.is_large_string(kind)):
        raise ValueError(f"正文列必须是字符串，{column!r} 的类型是 {kind}")
    metadata_columns = [name for name in ("source", "domain", "license") if name in schema.names and name != column]
    for batch in parquet.iter_batches(batch_size=batch_rows, columns=[column, *metadata_columns]):
        yield from batch.to_pylist()


def mixed_records(source, config, supplement, excluded):
    """顺序读取两个文件并按剩余行数随机交错，避免把全部增量集中在语料末尾。"""
    def rows(path):
        return iter_parquet_records(path, config["text_column"], config["parquet_batch_rows"])

    if supplement is None:
        yield from rows(source)
        return
    total = pq.ParquetFile(source).metadata.num_rows
    if any(type(i) is not int or not 0 <= i < total for i in excluded):
        raise ValueError("主库排除行号与输入不符")
    main = (row for i, row in enumerate(rows(source)) if i not in excluded)
    extra = rows(supplement)
    m, n = total - len(excluded), pq.ParquetFile(supplement).metadata.num_rows
    rng = random.Random(42)
    while m and n:
        if rng.randrange(m + n) < m:
            yield next(main)
            m -= 1
        else:
            yield next(extra)
            n -= 1
    yield from main
    yield from extra


def prepare_documents(source: Path, database: Path, config: dict, *, supplement=None, excluded=frozenset()) -> dict:
    """对已审核语料做最终的全文精确去重和稳定划分。"""
    counts = {key: 0 for key in (
        "source_rows", "null_rows", "empty_rows", "too_long_rows",
        "reserved_token_rows", "duplicate_rows", "accepted_documents",
    )}
    split_counts = {split: 0 for split in SPLITS}
    # sqlite3.Connection 的上下文协议只提交/回滚，不关闭连接。
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA cache_size=-32768")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute(
            "CREATE TABLE documents (digest TEXT PRIMARY KEY, split TEXT NOT NULL, text TEXT NOT NULL, "
            "source TEXT, domain TEXT, license TEXT)"
        )
        for row in mixed_records(source, config, supplement, excluded):
            raw = row[config["text_column"]]
            counts["source_rows"] += 1
            if raw is None:
                counts["null_rows"] += 1
                continue
            if len(raw) > config["max_document_chars"]:
                counts["too_long_rows"] += 1
                continue
            text = normalize_text(raw)
            if not text:
                counts["empty_rows"] += 1
                continue
            if any(token in text for token in SPECIAL_TOKENS):
                counts["reserved_token_rows"] += 1
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            split = split_for_digest(digest, config["validation_fraction"], config["test_fraction"])
            metadata = []
            for key in ("source", "domain", "license"):
                value = row.get(key)
                metadata.append(value if value is None or isinstance(value, str) else json.dumps(value, ensure_ascii=False))
            cursor = connection.execute(
                "INSERT OR IGNORE INTO documents VALUES (?, ?, ?, ?, ?, ?)", (digest, split, text, *metadata)
            )
            if cursor.rowcount == 0:
                counts["duplicate_rows"] += 1
            else:
                counts["accepted_documents"] += 1
                split_counts[split] += 1
            if counts["source_rows"] % 10000 == 0:
                connection.commit()
                print(f"整理原始行 {counts['source_rows']:,}，保留 {counts['accepted_documents']:,} 篇", flush=True)
        connection.commit()
        source_count = connection.execute("SELECT COUNT(DISTINCT source) FROM documents").fetchone()[0]
        source_counts = [
            {"source": name, "documents": number}
            for name, number in connection.execute(
                "SELECT source, COUNT(*) AS n FROM documents GROUP BY source ORDER BY n DESC, source LIMIT 100"
            )
        ]
    # 下游必须有独立验证/测试集；小样本不能静默降级为训练集评估。
    if any(count == 0 for count in split_counts.values()):
        raise ValueError(f"划分后存在空集合：{split_counts}。请增加原始样本，或在独立测试配置调整比例。")
    return {
        **counts, "split_documents": split_counts, "distinct_non_null_sources": source_count,
        "top_100_sources": source_counts,
        "metadata_policy": "preserve source/domain/license when present; duplicates keep first occurrence",
    }


def iter_documents(database: Path, split: str | None = None, *, sample=False) -> Iterator[tuple[str, str]]:
    # tokenizers 会把连续的 next() 调用交给不同线程；这是一个串行消费的
    # Python generator（并发重入会由 Python 拒绝），不涉及共享连接写入。
    # 允许线程切换，同时通过只读 URI 和显式 close 限定连接生命周期。
    with closing(sqlite3.connect(
        f"{database.as_uri()}?mode=ro", uri=True, check_same_thread=False,
    )) as connection:
        query = "SELECT split, text FROM documents"
        arguments = ()
        if split is not None:
            query += " WHERE split = ?"
            arguments = (split,)
        # SHA-256 顺序等价于稳定的伪随机抽样。走主键索引，避免排序全部正文。
        # 分词器只读训练集，编码仍按已交错的 rowid 流式读取。
        order = "digest" if sample else "rowid"
        for item in connection.execute(query + " ORDER BY " + order, arguments):
            yield item
