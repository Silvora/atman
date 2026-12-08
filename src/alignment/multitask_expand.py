"""从已登记的公开训练来源构建全量专项 Parquet，并记录各类实际通过的条数。"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import islice
import json
from pathlib import Path
import tempfile

from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq

from . import coverage_general, coverage_lookup, coverage_notices, coverage_writing
from .data import load_sft_tokenizer
from .multitask_data import ROOT, excluded_prompts, normalized, user_keys

CATEGORIES = {
    "号码提取", "字段提取", "JSON结构化", "多轮记忆", "顺序读取", "基础算术", "信息更新与实体辨别",
    "通知写作", "礼貌改写", "信息摘要", "多轮修改", "信息分类", "日常交流", "翻译", "摘要与标题",
    "改写润色", "写作与表达", "实用建议", "知识解释", "阅读理解", "多轮交流", "其他中文问答",
}
CONTEXT_LIMIT = 512
SCHEMA = pa.schema([
    ("messages", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
    ("task", pa.string()), ("source", pa.string()), ("source_ref", pa.string()),
])
TOKENIZER_PATH = ROOT / "outputs/tokenizer/tokenizer.json"


def read_rows(path):
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=1024):
            yield from batch.to_pylist()


def history_digest(messages):
    # 分隔符经 normalized 处理后不会出现在单条用户消息中。保存定长指纹以控制内存。
    keys = user_keys(messages)
    if not keys or not all(keys):
        return None, keys
    return hashlib.sha256("\x1f".join(keys).encode("utf-8")).digest(), keys


def qualified_rows(records, tokenizer, blocked, seen, reasons):
    """先检查评测隔离，再验证完整序列长度；只有真正入选才占用去重键。"""
    stream = iter(records)
    while batch := list(islice(stream, 512)):
        pending, texts = [], []
        for record in batch:
            reasons["candidates"] += 1
            task, messages = record["task"], record["messages"]
            if task not in CATEGORIES or not record["source"] or not record["source_ref"]:
                raise ValueError(f"不完整的专项来源或任务：{task}, {record['source_ref']}")
            if (len(messages) < 2 or [m["role"] for m in messages[-2:]] != ["user", "assistant"]
                    or any(m["role"] not in {"assistant", "user", "system"} or not m["content"].strip()
                           for m in messages)):
                reasons["invalid_messages"] += 1
                continue
            key, keys = history_digest(messages)
            if key is None:
                reasons["empty_normalized_prompt"] += 1
                continue
            original = record.get("original_prompt")
            if (any(k in blocked for k in keys)
                    or (original and normalized(original) in blocked)
                    or any(normalized(q) in blocked for q in record.get("original_history", ()))):
                reasons["heldout_prompt"] += 1
                continue
            if key in seen:
                reasons["duplicate_history"] += 1
                continue
            pending.append((key, record))
            texts.extend(m["content"] for m in messages)
        if not texts:
            continue
        encodings = iter(tokenizer.encode_batch(texts, add_special_tokens=False))
        for key, record in pending:
            lengths = [len(next(encodings).ids) for _ in record["messages"]]
            context = 1 + 2 * len(lengths) + sum(lengths)
            if context > CONTEXT_LIMIT:
                reasons["over_context"] += 1
                continue
            if key in seen:
                reasons["duplicate_history"] += 1
                continue
            seen.add(key)
            reasons["accepted"] += 1
            yield {k: record[k] for k in SCHEMA.names}, context, lengths[-1]


def annotated_sources(raw):
    from .multitask_public_structured import labeled_classifications
    from .public_extraction import cmrc_rows, rows as cluener
    from .public_lookup import rows as lookup_rows
    from .public_math import rows as math_rows
    from .public_memory import rows as memory_rows

    yield cluener(raw / "cluener_public.zip")
    yield cmrc_rows(raw / "cmrc2018_train.json")
    yield math_rows(raw / "math23k_train.json")
    yield memory_rows(raw / "risawoz_dst.zip")
    yield lookup_rows(raw / "crosswoz_train.zip")
    yield labeled_classifications(raw / "firefly-train-1.1M.jsonl")
    yield coverage_writing.rows(raw)
    yield coverage_lookup.rows(raw)
    yield coverage_notices.rows(raw)
    yield coverage_general.daily_dialogues(raw / "xdailydialog_zh_train.txt")
    yield coverage_general.drcd_rows(raw / "drcd_train.json")
    yield coverage_general.kbqa_rows(raw / "nlpcc_kbqa.train")
    yield coverage_general.dictionary_rows(raw / "xinhua_idioms.json")
    yield coverage_general.instruction_rows(raw)


def publish(sources, output, tokenizer, blocked):
    counts, reasons, answers = Counter(), Counter(), Counter()
    by_source = defaultdict(Counter)
    max_context, seen, buffer = 0, set(), []
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "dataset.parquet"
        with pq.ParquetWriter(path, SCHEMA, compression="zstd", store_schema=False) as writer:
            for index, pool in enumerate(sources, 1):
                for row, context, answer_length in qualified_rows(pool, tokenizer, blocked, seen, reasons):
                    counts[row["task"]] += 1
                    by_source[row["source"]][row["task"]] += 1
                    answers[answer_length] += 1
                    max_context = max(max_context, context)
                    buffer.append(row)
                    if len(buffer) == 4096:
                        writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                        buffer.clear()
                print(f"已完成候选流 {index}，累计检查 {reasons['candidates']:,} 条，入选 {len(seen):,} 条", flush=True)
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
            if CATEGORIES - counts.keys():
                raise ValueError(f"缺少专项任务：{sorted(CATEGORIES - counts.keys())}")
            manifest = {
                "rows": counts.total(), "selection": "all_eligible", "per_task_limit": None,
                "counts": dict(sorted(counts.items())),
                "sources": {s: c.total() for s, c in sorted(by_source.items())},
                "source_task_counts": {s: dict(sorted(c.items())) for s, c in sorted(by_source.items())},
                "filter_counts": dict(reasons), "context_limit": CONTEXT_LIMIT,
                "excluded_user_prompts": len(blocked), "max_context_tokens": max_context,
                "max_answer_tokens": max(answers), "answer_token_length_counts": dict(sorted(answers.items())),
                "tokenizer_sha256": hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest(),
            }
            writer.add_key_value_metadata({"multitask_manifest": json.dumps(manifest, ensure_ascii=False)})
        path.replace(output)
    print(json.dumps({"output": str(output), "rows": counts.total(), "counts": dict(sorted(counts.items())),
                      "filter_counts": dict(reasons)}, ensure_ascii=False, indent=2), flush=True)
    return manifest


def main():
    from .full_candidates import legacy_pools
    from itertools import chain

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/processed/minimind/train.jsonl")
    parser.add_argument("--base-parquet", type=Path, help="兼容旧命令；全量构建仍须读取原始训练来源")
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/sft_multitask_full_zh.parquet")
    args = parser.parse_args()
    if args.base_parquet:
        if args.base_parquet.resolve() == args.output.resolve():
            parser.error("旧 Parquet 和全量输出不能指向同一文件")
        print("全量构建将扫描原始数据，旧专项 Parquet 不能提供当时跳过的样本。", flush=True)
    raw = ROOT / "data/raw"
    tokenizer, _ = load_sft_tokenizer(TOKENIZER_PATH)
    publish(chain(annotated_sources(raw), legacy_pools(raw, args.train)), args.output, tokenizer, excluded_prompts(ROOT))


if __name__ == "__main__":
    main()
