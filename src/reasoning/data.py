"""把可追溯的公开训练分区转换成 S/M 共用的 RL 数据，按材料分组留出。"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

from ahocorasick_rs import BytesAhoCorasick, Implementation
from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq

from ..alignment.data import ROOT, load_sft_tokenizer
from ..utils.generation import encode_history
from ..alignment.sft.multitask import normalized
from ..pretraining.data import sha256_file
from .sources import SOURCES, TASKS, arithmetic_key, candidates

OUTPUT = ROOT / "data/processed/rl"
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
CONTEXT = 512
RESPONSE_RESERVE = 48
FORMAT = 2
BAD = re.compile(r"<\||\ufffd|https?://|[\x00-\x08\x0b-\x1f]|1[3-9][0-9]{9}|[0-9]{16,}")
EXPRESSION = re.compile(r"(?<![0-9.*/+\-])([0-9]{1,3})\s*([+*/×÷\-])\s*([0-9]{1,3})(?![0-9.*/+\-])")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def group_split(group):
    return "validation" if int(group[:16], 16) < 2**64 // 10 else "train"


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_candidates(raw, stats):
    rows, conflicts = {}, set()
    for name in SOURCES:
        counts = stats[name]
        for ref, item in candidates(raw / name, counts):
            if not item:
                counts["outside_scope_or_invalid"] += 1
                continue
            if (any(BAD.search(m["content"]) for m in item["messages"])
                    or not item["identity"] or not item["group"]):
                counts["bad_text"] += 1
                continue
            key = item.pop("identity")
            item["source_ref"] = ref
            item["group"] = digest(item["group"])
            if key in rows:
                counts["duplicate"] += 1
                if rows[key]["answer"] != item["answer"]:
                    conflicts.add(key)
            else:
                rows[key] = item
        print(f"{name} 已扫描 {counts['read']:,} 条", flush=True)
    for key in conflicts:
        name = rows.pop(key)["source_ref"].split(":")[0]
        stats[name]["conflicting_label"] += 1
    return rows


def prior_examples(path):
    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(batch_size=2048, columns=["messages"]):
                for history in batch.column(0).to_pylist():
                    yield [m["content"] for m in history if m["role"] in ("user", "assistant")]
    else:
        for row in json_rows(path):
            if "original_text" in row:
                yield [row["original_text"]]
            if "messages" in row:
                yield [m["content"] for m in row["messages"] if m["role"] in ("user", "assistant")]
            if "turns" in row:
                yield [turn["user"] for turn in row["turns"]]


def prior_matches(paths, rows):
    """比对指令包装前的材料、完整提问和多轮历史。算式保留运算符及顺序。"""
    materials = defaultdict(set)
    for key, row in rows.items():
        if row["task"] == "基础算术":
            continue
        materials[normalized(row["material"])].add(key)
        materials[normalized("".join(m["content"] for m in row["messages"]))].add(key)
    patterns = [k.encode() for k in materials if len(k) >= 12]
    index = BytesAhoCorasick(patterns, implementation=Implementation.ContiguousNFA) if patterns else None
    matches = set()
    for path in paths:
        for turns in prior_examples(path):
            text = "\n".join(turns)
            clean = normalized(text)
            matches.update(materials.get(clean, ()))
            if index:
                for i, _, _ in index.find_matches_as_indexes(clean.encode(), overlapping=True):
                    matches.update(materials[patterns[i].decode()])
            for line in text.splitlines():
                if len(line) < 32:
                    matches.update(materials.get(normalized(line), ()))
            if any(char in text for char in "+-*/×÷＋－＊／"):
                for a, op, b in EXPRESSION.findall(unicodedata.normalize("NFKC", text)):
                    key = arithmetic_key(int(a), {"×": "*", "÷": "/"}.get(op, op), int(b))
                    if key in rows:
                        matches.add(key)
        print(f"前序语料排重 {path.name}，累计命中 {len(matches):,} 题", flush=True)
    return matches


def pretrain_matches(paths, rows):
    """在预训练正文中查长材料原文，禁止跨文档命中。"""
    keys = defaultdict(set)
    for key, row in rows.items():
        if len(row["material"]) >= 12:
            keys[row["material"].encode()].add(key)
    patterns = list(keys)
    if not paths or not patterns:
        return set()
    index = BytesAhoCorasick(patterns, implementation=Implementation.ContiguousNFA)

    def scan(job):
        path, groups = job
        hits = set()
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(1024, row_groups=groups, columns=["text"], use_threads=False):
                # 使用分隔符，防止相邻文档拼成一道题。
                text = b"\0".join((doc or "").encode() for doc in batch.column(0).to_pylist())
                for i, _, _ in index.find_matches_as_indexes(text, overlapping=True):
                    hits.update(keys[patterns[i]])
        return hits

    matches = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in paths:
            with pq.ParquetFile(path) as table:
                groups = range(table.num_row_groups)
            for hits in pool.map(scan, [(path, list(groups[i::4])) for i in range(4)]):
                matches.update(hits)
            print(f"预训练正文排重 {path.name}，累计命中 {len(matches):,} 题", flush=True)
    return matches


def build(raw, prior, pretrain, tokenizer, ids, stats):
    rows = load_candidates(raw, stats)
    excluded = prior_matches(prior, rows)
    pre_matches = pretrain_matches(pretrain, rows)
    splits = {"train": [], "validation": []}
    for key, row in rows.items():
        counts = stats[row["source_ref"].split(":")[0]]
        if key in excluded or key in pre_matches:
            counts["prior_match" if key in excluded else "pretrain_match"] += 1
            continue
        prompt = encode_history(row["messages"], tokenizer, ids)
        target = tokenizer.encode(row["answer"], add_special_tokens=False).ids
        if (len(prompt) + RESPONSE_RESERVE - 1 > CONTEXT or len(target) + 1 > RESPONSE_RESERVE
                or ids["<|unk|>"] in prompt or ids["<|unk|>"] in target
                or tokenizer.decode(target, skip_special_tokens=False) != row["answer"]):
            counts["length_or_encoding"] += 1
            continue
        split = group_split(row["group"])
        counts[split] += 1
        del row["material"]
        splits[split].append(row)
    return splits


def prepare(output):
    raw, processed = ROOT / "data/raw", ROOT / "data/processed"
    prior = [
        processed / "alignment/general.parquet", processed / "alignment/heldout.jsonl",
        processed / "sft_specialty/train.parquet", raw / "eval_tasks.parquet", raw / "sft_heldout.parquet",
        raw / "ape210k_valid.jsonl", processed / "sft_dialogues/evaluation.jsonl",
        *(p for p in (processed / "dpo_shared/train.jsonl", processed / "dpo_shared/validation.jsonl") if p.is_file()),
        *sorted((ROOT / "data/eval").glob("*.jsonl")),
    ]
    pretrain = [p for p in (raw / "pretrain_mini.parquet", processed / "pretrain_zh/supplement.parquet") if p.is_file()]
    inputs = [*(raw / name for name in SOURCES), *prior, TOKENIZER]
    missing = [str(path.relative_to(ROOT)) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少数据准备输入 " + ", ".join(missing))
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output) as directory:
        tokenizer, ids = load_sft_tokenizer(TOKENIZER)
        stats = {name: Counter() for name in SOURCES}
        splits = build(raw, prior, pretrain, tokenizer, ids, stats)
        for name, counts in stats.items():
            accounted = sum(n for reason, n in counts.items() if reason != "read")
            if accounted != counts["read"]:
                raise ValueError(f"{name} 过滤计数不一致")
        manifest = {
            "format_version": FORMAT, "tokenizer_sha256": sha256_file(TOKENIZER),
            "source_split": "train", "sources": SOURCES, "by_source": stats,
            "source_ref": "filename[:zip_member]:row[:question], 1-based",
            "grouping": "sha256 of material, number-masked story, premise or operand pair",
            "context": CONTEXT, "response_reserve": RESPONSE_RESERVE,
            "pretrain_exact_match_min_chars": 12,
            "usage": "Research only. C3 non-commercial research, OCNLI CC BY-NC 2.0. See docs/sft.md.",
            "input_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in [*inputs, *pretrain]},
            "counts": {split: len(rows) for split, rows in splits.items()},
            "by_task": {}, "splits_sha256": {},
        }
        staging = Path(directory)
        for split, available in splits.items():
            counts = Counter(r["task"] for r in available)
            if set(counts) != set(TASKS):
                raise ValueError(f"{split} 缺少任务 {set(TASKS) - set(counts)}")
            manifest["by_task"][split] = counts
            path = staging / f"{split}.parquet"
            pq.write_table(pa.Table.from_pylist(available), path, compression="zstd")
            manifest["splits_sha256"][split] = sha256_file(path)
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name in ("train.parquet", "validation.parquet", "manifest.json"):
            (staging / name).replace(output / name)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    print(json.dumps(prepare(parser.parse_args().output_dir), ensure_ascii=False, indent=2))
