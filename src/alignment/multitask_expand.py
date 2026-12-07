"""将公开训练集中的原始指令与回答去重、编码校验并原子写入专项语料。"""
from collections import Counter
import hashlib
from itertools import chain, islice
import json
from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data import load_sft_tokenizer
from .multitask_data import ROOT, SEED, excluded_prompts, natural_candidate, user_keys

PER_TASK = 10_000
CATEGORIES = {
    "号码提取", "字段提取", "JSON结构化", "多轮记忆", "顺序读取", "基础算术", "信息更新与实体辨别",
    "通知写作", "礼貌改写", "信息摘要", "多轮修改", "信息分类", "日常交流", "翻译", "摘要与标题",
    "改写润色", "写作与表达", "实用建议", "知识解释", "阅读理解", "多轮交流", "其他中文问答",
}
PUBLIC_SOURCES = {"minimind", "minimind_daily", "belle", "belle_train_2m_cn", "firefly",
                  "tinybrain_sft_train", "xdailydialog_zh", "crosswoz"}


def seed_rows(train):
    """从上游对话的本地清洗文件恢复已核对的原文，索引只保存来源偏移和任务名。"""
    with open(train, "rb") as source, (ROOT / "data/curated/minimind_train_offsets.jsonl").open() as index:
        for line in index:
            offset, task = json.loads(line)
            source.seek(offset)
            selected = natural_candidate(json.loads(source.readline())["messages"])
            if selected is None or selected[0] != task:
                raise ValueError(f"MiniMind 训练源与原始索引不匹配，字节偏移 {offset}")
            yield {"task": task, "source": "minimind", "source_ref": str(offset), "messages": selected[1]}



def merge_sources(seed, sources, tokenizer, blocked, per_task):
    """同一用户历史最多用一次，完整的对话和训练结束标记须装进上下文。"""
    categories = CATEGORIES
    rows, lengths, context_lengths, seen = [], [], [], set()
    counts = Counter()

    for is_seed, records in chain([(True, seed)], ((False, pool) for pool in sources)):
        stream = iter(records)
        while chunk := list(islice(stream, 256)):
            texts, accepted = [], []
            for record in chunk:
                task = record["task"]
                if record["source"] not in PUBLIC_SOURCES:
                    raise ValueError(f"预期公开数据来源，收到 {record['source']}")
                if task not in categories:
                    raise ValueError(f"未知任务 {task}")
                if counts[task] >= per_task:
                    continue
                messages = record["messages"]
                keys = tuple(user_keys(messages))
                if not keys or not all(keys) or keys in seen or any(key in blocked for key in keys):
                    if is_seed:
                        raise ValueError("基础集有重复题或与留出集重合")
                    continue
                if (len(messages) < 2 or messages[-2]["role"] != "user" or messages[-1]["role"] != "assistant"
                        or any(m["role"] not in {"system", "assistant", "user"} or not m["content"].strip()
                               for m in messages)):
                    raise ValueError(f"对话字段有误 {record['source_ref']}")
                texts.extend(m["content"] for m in messages)
                accepted.append((record, keys))
            if not texts:
                continue
            encodings = iter(tokenizer.encode_batch(texts, add_special_tokens=False))
            for record, keys in accepted:
                messages, task = record["messages"], record["task"]
                token_lengths = [len(next(encodings).ids) for _ in messages]
                context = 1 + 2 * len(messages) + sum(token_lengths)
                if keys in seen or counts[task] >= per_task or context > 512:
                    if is_seed:
                        raise ValueError("基础训练对话校验失败")
                    continue
                seen.add(keys)
                counts[task] += 1
                row = {k: record[k] for k in ("messages", "task", "source", "source_ref")}
                if row["source"] == "belle":
                    row["source"] = "belle_train_2m_cn"
                rows.append(row)
                lengths.append(token_lengths[-1])
                context_lengths.append(context)
    return rows, counts, lengths, context_lengths


def read_rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
        yield from batch.to_pylist()


def publish(seed, sources, output, per_task, tokenizer, blocked):
    rows, counts, lengths, contexts = merge_sources(seed, sources, tokenizer, blocked, per_task)
    # 稳定混排，分阶段取得候选与从原始文件一次性重建具有相同的成品顺序。
    def order(row):
        identity = json.dumps([row["source"], row["source_ref"], row["task"], row["messages"]],
                              ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(identity.encode()).digest()

    rows.sort(key=order)
    summary = {
        "seed": SEED, "rows": len(rows), "per_task_target": per_task,
        "counts": dict(sorted(counts.items())), "sources": dict(sorted(Counter(r["source"] for r in rows).items())),
        "seed_rows": len(seed), "context_limit": 512, "max_context_tokens": max(contexts),
        "excluded_user_prompts": len(blocked), "answer_tokens_le_128": sum(n <= 128 for n in lengths),
        "answer_tokens_percentiles": dict(zip(("p25", "p50", "p75", "p95"), map(int, np.percentile(lengths, [25,50,75,95])))),
        "max_answer_tokens": max(lengths),
        "tokenizer_sha256": hashlib.sha256((ROOT / "outputs/tokenizer/tokenizer.json").read_bytes()).hexdigest(),
        "source_note": "采用公开项目发布的任务和回答，按任务类型自动筛选和去重；类别标签及参考答案未逐条人工审核。",
    }
    schema = pa.Table.from_pylist(rows[:1]).schema.with_metadata(
        {b"multitask_manifest": json.dumps(summary, ensure_ascii=False).encode()})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "expanded.parquet"
        with pq.ParquetWriter(path, schema, compression="zstd") as writer:
            for i in range(0, len(rows), 4096):
                writer.write_table(pa.Table.from_pylist(rows[i:i+4096], schema=schema))
        path.replace(output)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    import argparse
    from filelock import FileLock
    from .multitask_context import extract as crosswoz_records
    from .multitask_daily import additional_daily_records
    from .multitask_open import additional_open_records
    from .multitask_public_structured import read_public_tasks
    from .multitask_supplement import BELLE_SOURCE, belle_candidates

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/processed/minimind/train.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/sft_multitask_zh.parquet")
    args = parser.parse_args()
    tokenizer, _ = load_sft_tokenizer(ROOT / "outputs/tokenizer/tokenizer.json")
    blocked = excluded_prompts(ROOT)
    seed = list(seed_rows(args.train))
    paths = {"minimind": args.train, "belle": BELLE_SOURCE, "firefly": ROOT / "data/raw/firefly-train-1.1M.jsonl"}

    def pools():
        yield read_public_tasks(paths, blocked, tokenizer, quota=10200)
        yield additional_daily_records(args.train, [], blocked, tokenizer, per_task=10500)
        yield additional_open_records(args.train, seed, blocked, tokenizer, per_task=10100)
        yield belle_candidates(BELLE_SOURCE, blocked, tokenizer, limit=10800)
        yield crosswoz_records(ROOT / "data/raw/crosswoz_train.zip", tokenizer, blocked)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output) + ".lock"):
        publish(seed, pools(), args.output, PER_TASK, tokenizer, blocked)


if __name__ == "__main__":
    main()
