"""将公开的中文算术原题构建为带可验证数值答案的 RL 数据。"""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq

from ..alignment.data import ROOT, load_sft_tokenizer
from ..alignment.evaluate import encode_history
from ..alignment.sft.multitask import CJK, normalized
from ..alignment.sources.math import equation_value
from ..pretraining.data import sha256_file


OUTPUT = ROOT / "data/processed/rl"
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
CONTEXT = 512
RESPONSE_RESERVE = 48
INSTRUCTION = "\n只写一个数值，不写过程和单位。可用整数、小数或分数。"
NUMBER = re.compile(r"-?(?:[0-9]{1,24}(?:\.[0-9]{1,24})?|[0-9]{1,24}/[0-9]{1,24})")
UNSUITABLE = re.compile(
    r"如图|下图|右图|左图|图表|下表|上表|表中|图中|示意图|选项|四舍五入|保留.{0,5}小数|"
    r"百分之几|百分数|百分比|列方程|写出算式|分别是多少|<\||\ufffd|https?://"
)


def number(text):
    text = unicodedata.normalize("NFKC", text).strip()
    if NUMBER.fullmatch(text):
        try:
            return Fraction(text)
        except ZeroDivisionError:
            return None
    return None


def response_number(text):
    # 全串校验可拒绝多答案和重复输出，只容许常见的答案前缀与句末标点。
    text = unicodedata.normalize("NFKC", text).strip()
    text = re.sub(r"^(?:答案|答)\s*:\s*", "", text)
    if text.endswith("。"):
        text = text[:-1]
    return number(text)


def question_keys(text):
    return {key for value in (text, text.partition("\n")[0]) if (key := normalized(value))}


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def filter_rows(records, tokenizer, ids, counts):
    rows, conflicts = {}, set()
    for record in records:
        counts["source"] += 1
        question = record["original_text"].strip()
        if (not CJK.search(question) or not 5 <= len(question) <= 400 or UNSUITABLE.search(question)
                or "\n" in question or re.search(r"_{2,}|（\s*）|\(\s*\)", question)):
            counts["unsuitable_question"] += 1
            continue
        gold = number(record["ans"].strip().removeprefix("(").removesuffix(")"))
        try:
            valid = gold is not None and equation_value(record["equation"], allow_powers=True) == gold
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            valid = False
        if not valid:
            counts["unverified_answer"] += 1
            continue
        key = normalized(question)
        if not key:
            continue
        prompt = question + INSTRUCTION
        history = [{"role": "user", "content": prompt}]
        if len(encode_history(history, tokenizer, ids)) + RESPONSE_RESERVE - 1 > CONTEXT:
            counts["over_context"] += 1
            continue
        if key in rows:
            counts["duplicate"] += 1
            if rows[key]["answer"] != str(gold):
                conflicts.add(key)
            continue
        rows[key] = {"prompt": prompt, "answer": str(gold), "source_ref": f"ape210k:{record['id']}"}
    for key in conflicts:
        del rows[key]
    counts["conflicting_questions"] = len(conflicts)
    return rows


def prior_matches(paths, candidates):
    """只保留命中集合，流式扫描前序阶段题面。"""
    matches = set()
    for path in paths:
        if path.suffix == ".parquet":
            with pq.ParquetFile(path) as parquet:
                batches = parquet.iter_batches(batch_size=2048, columns=["messages"])
                for batch in batches:
                    for messages in batch.column(0).to_pylist():
                        for message in messages:
                            if message["role"] == "user":
                                matches.update(question_keys(message["content"]) & candidates)
        else:
            for row in json_rows(path):
                for message in row.get("messages", []):
                    if message["role"] == "user":
                        matches.update(question_keys(message["content"]) & candidates)
                for turn in row.get("turns", []):
                    matches.update(question_keys(turn["user"]) & candidates)
    return matches


def split_rows(rows):
    """数字替换后题面相同的题保持在同一分区。"""
    splits = {"train": [], "validation": []}
    for row in rows:
        question = unicodedata.normalize("NFKC", row["prompt"].partition("\n")[0])
        template = normalized(re.sub(r"[0-9]+(?:\.[0-9]+)?", "数值", question))
        digest = hashlib.sha256(template.encode()).digest()
        split = "validation" if int.from_bytes(digest[:8], "big") < 2**64 // 10 else "train"
        splits[split].append(row)
    return splits


def prepare(output):
    raw = ROOT / "data/raw"
    source = raw / "ape210k_valid.jsonl"
    processed = ROOT / "data/processed"
    prior = [
        processed / "alignment/general.parquet", processed / "alignment/heldout.jsonl",
        processed / "sft_specialty/train.parquet", raw / "eval_tasks.parquet", raw / "sft_heldout.parquet",
        *(p for p in (processed / "dpo_shared/train.jsonl", processed / "dpo_shared/validation.jsonl",
                       processed / "sft_dialogues/evaluation.jsonl") if p.is_file()),
        *sorted((ROOT / "data/eval").glob("*.jsonl")),
    ]
    inputs = [source, *prior, TOKENIZER]
    missing = [str(path.relative_to(ROOT)) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少数据准备输入 " + ", ".join(missing))
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output) as directory:
        tokenizer, ids = load_sft_tokenizer(TOKENIZER)
        counts = Counter()
        rows = filter_rows(json_rows(source), tokenizer, ids, counts)
        matches = prior_matches(prior, set(rows))
        counts["prior_prompt_match"] = len(matches)
        splits = split_rows(row for key, row in rows.items() if key not in matches)
        manifest = {"format_version": 1, "tokenizer_sha256": sha256_file(TOKENIZER),
                    "source": {"name": "ape210k", "upstream_split": "validation",
                               "file": source.name, "sha256": sha256_file(source)},
                    "filter_counts": counts, "counts": {split: len(rows) for split, rows in splits.items()},
                    "splits_sha256": {}}
        staging = Path(directory)
        for split, available in splits.items():
            if not available:
                raise ValueError(f"{split} 过滤后没有可用的题目")
            path = staging / f"{split}.parquet"
            pq.write_table(pa.Table.from_pylist(available), path, compression="zstd")
            manifest["splits_sha256"][split] = sha256_file(path)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in ("train.parquet", "validation.parquet", "manifest.json"):
            (staging / name).replace(output / name)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    print(json.dumps(prepare(parser.parse_args().output_dir), indent=2))
