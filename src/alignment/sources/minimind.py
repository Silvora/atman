"""从固定版本的 MiniMind 原始对话重建专项 SFT 字节偏移索引引用的训练划分。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw/sft_t2t.jsonl"
TRAIN = ROOT / "data/processed/minimind/train.jsonl"
TRAIN_SHA256 = "790a9d085bbe2084961200623667269512c732f2a905e45a131d8b47a9f35d22"
ROLE_MAP = {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant"}


def normalize(record):
    if not isinstance(record, dict):
        return None
    turns = record.get("messages")
    if turns is None:
        turns = record.get("conversations")
    if not isinstance(turns, list):
        return None
    messages = []
    for turn in turns:
        if not isinstance(turn, dict):
            return None
        role = str(turn.get("role", turn.get("from")))
        role = ROLE_MAP.get(role, role)
        content = turn.get("content", turn.get("value"))
        if role not in {"user", "assistant", "system", "tool"} or not isinstance(content, str):
            return None
        content = content.strip()
        if content:
            messages.append({"role": role, "content": content})
    if {"user", "assistant"} <= {m["role"] for m in messages}:
        return messages
    return None


def write_train(source, output):
    """同一规范化对话按哈希划分。索引使用 UTF-8 字节偏移，换行固定为 LF。"""
    digest = hashlib.sha256()
    counts = Counter()
    for line in source:
        try:
            messages = normalize(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            messages = None
        if messages is None:
            counts["invalid"] += 1
            continue
        key = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        bucket = int.from_bytes(hashlib.sha256(("42:" + key).encode()).digest()[:8], "big") / 2**64
        if bucket < 0.02:
            counts["validation"] += 1
            continue
        encoded = (json.dumps({"messages": messages}, ensure_ascii=False) + "\n").encode()
        output.write(encoded)
        digest.update(encoded)
        counts["train"] += 1
    return digest.hexdigest(), counts


def prepare(source, train):
    train.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(train) + ".lock"):
        if train.is_file():
            with train.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() == TRAIN_SHA256:
                    print(f"训练划分已通过校验，可直接使用 {train}")
                    return
            raise ValueError(f"已有训练划分与索引的 SHA-256 不符，请先移走 {train}")
        if not source.is_file():
            raise FileNotFoundError("请先运行 bash scripts/download_data.sh --sft 下载 MiniMind 原始对话")
        with TemporaryDirectory(dir=train.parent) as tmp:
            stage = Path(tmp) / "train.jsonl"
            with source.open("rb") as raw, stage.open("wb") as out:
                digest, counts = write_train(raw, out)
            if digest != TRAIN_SHA256:
                raise ValueError(f"训练划分与专项索引不匹配，得到 SHA-256 {digest}，请核对上游版本")
            stage.replace(train)
        print(f"已写入 {train}，训练 {counts['train']:,} 条，留出 {counts['validation']:,} 条。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW, help="固定版本的 sft_t2t.jsonl")
    parser.add_argument("--output", type=Path, default=TRAIN, help="已清洗并排除留出样本的训练文件")
    args = parser.parse_args()
    try:
        prepare(args.input, args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
