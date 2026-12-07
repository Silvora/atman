"""将多轮 Parquet 对话编码为共用的 SFT 样本；只有当前助手回复参与损失计算。"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import struct

from filelock import FileLock
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
import torch
from torch.nn.utils.rnn import pad_sequence

from src.pretraining.data import SPECIAL_TOKENS, sha256_file


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation")
IGNORE = -100
# 每个索引记录两个位置：完整序列在 token 文件的起点、首个监督 token 在序列内的位置。
INDEX_DTYPE = np.dtype([("offset", "<u8"), ("prefix", "<u4")])
INDEX_RECORD = struct.Struct("<QI")


def _conversation(messages):
    if not isinstance(messages, list):
        return [], "invalid_messages"
    if any(isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls"))
           for m in messages):
        return [], "tool_conversations"

    turns = []
    have_user = False
    last_answer = 0
    for message in messages:
        if not isinstance(message, dict):
            return [], "invalid_messages"
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            return [], "invalid_messages"
        if not content.strip():
            continue
        if role == "user":
            have_user = True
        if role == "assistant" and not have_user:
            return [], "assistant_without_user"
        # 原样保留代码缩进。统一换行以使跨系统的相同对话进入同一集合。
        turns.append((role, content.replace("\r\n", "\n").replace("\r", "\n")))
        if role == "assistant":
            last_answer = len(turns)
    if last_answer == 0:
        return [], "no_answer"
    return turns[:last_answer], None


def _examples(turns, encodings, ids, max_seq_len, *, final_only=False):
    """每个目标只训练一次。长回复切成连续目标块，以之前的真实 token 为前缀。"""
    history = [ids["<|bos|>"]]
    capacity = max_seq_len + 1  # 下一 token 预测需要读取一对相邻位置。
    for i, (role, _) in enumerate(turns):
        content = next(encodings).ids
        history.append(ids[f"<|{role}|>"])
        answer = content + [ids["<|end|>"]]
        if role != "assistant" or (final_only and i < len(turns) - 1):
            history.extend(answer)
            history = history[-max_seq_len:]
            continue

        cursor = 0
        while cursor < len(answer):
            # 长提示和长回复相遇时，为近期提示保留至少半个窗口（历史不足则多放回复）。
            prefix_len = min(len(history), max(capacity // 2, capacity - (len(answer) - cursor)))
            target = answer[cursor:cursor + capacity - prefix_len]
            chunk = history[-prefix_len:] + target
            yield chunk, prefix_len
            history = chunk[-max_seq_len:]
            cursor += len(target)


def _write_source(source, explicit_split, writers, stats, tokenizer, ids, max_seq_len, heldout_digests):
    parquet = pq.ParquetFile(source)
    if "messages" not in parquet.schema_arrow.names:
        raise ValueError(f"{source} 缺少 messages 列")
    counts = Counter()
    print(f"开始编码 {source.name}，共 {parquet.metadata.num_rows:,} 条对话", flush=True)
    for batch in parquet.iter_batches(batch_size=64, columns=["messages"]):
        conversations = []
        texts = []
        for messages in batch.column(0).to_pylist():
            counts["rows"] += 1
            turns, reason = _conversation(messages)
            if reason:
                counts[reason] += 1
                continue
            serialized = json.dumps(turns, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            digest = hashlib.sha256(serialized).digest()
            if explicit_split == "validation":
                heldout_digests.add(digest)
            if explicit_split == "train" and digest in heldout_digests:
                counts["validation_overlap"] += 1
                continue
            split = explicit_split
            if split is None:
                split = "validation" if int.from_bytes(digest[:8], "big") < (2**64 * 2 // 100) else "train"
            conversations.append((split, turns))
            texts.extend(content for _, content in turns)
        # Rust 并行编码一个小批次，各样本的 role 和 end 标记在 Python 中显式插入。
        encodings = iter(tokenizer.encode_batch(texts, add_special_tokens=False))
        for split, turns in conversations:
            split_stats = stats[split]
            split_stats["conversations"] += 1
            split_stats["assistant_turns"] += sum(role == "assistant" for role, _ in turns)
            tokens_file, index_file = writers[split]
            for chunk, prefix_len in _examples(turns, encodings, ids, max_seq_len):
                index_file.write(INDEX_RECORD.pack(split_stats["tokens"], prefix_len))
                tokens_file.write(np.asarray(chunk, dtype="<u2").tobytes())
                split_stats["tokens"] += len(chunk)
                split_stats["samples"] += 1
                split_stats["target_tokens"] += len(chunk) - prefix_len
        if counts["rows"] % 8192 == 0:
            print(f"{source.name} 已读取 {counts['rows']:,}/{parquet.metadata.num_rows:,} 条对话", flush=True)
    return dict(counts)


def load_sft_tokenizer(tokenizer_path):
    """沿用预训练的角色编号，消息正文中的控制标记按普通文本编码。"""
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
    if list(ids.values()) != list(range(len(SPECIAL_TOKENS))) or tokenizer.get_vocab_size() > 65536:
        raise ValueError("分词器的角色标记或词表大小与 v3 预训练格式不符")
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tokenizer.encode_special_tokens = True
    return tokenizer, ids


def verify_cache(directory: Path, manifest: dict) -> None:
    """启动训练前检查两个分区，通用与专项训练共用同一份缓存清单。"""
    for split in SPLITS:
        SFTDataset(directory, split)
        for kind in ("tokens", "index"):
            name = f"{split}.{kind}"
            if sha256_file(directory / name) != manifest["files_sha256"][name]:
                raise ValueError(f"{name} 校验失败，缓存与清单不符")


def prepare_data(train_path: Path, validation_path: Path | None, tokenizer_path: Path,
                 output_dir: Path, max_seq_len: int = 512) -> dict:
    """指定验证集时排除其中完全相同的训练对话；默认对有效对话按内容哈希留出约 2%。"""
    if type(max_seq_len) is not int or not 1 <= max_seq_len <= 2**32 - 1:
        raise ValueError("max_seq_len 必须是正整数且能用 uint32 表示")
    train_path, tokenizer_path, output_dir = map(Path, (train_path, tokenizer_path, output_dir))
    sources = {"train": train_path}
    if validation_path is not None:
        sources = {"validation": Path(validation_path), "train": train_path}
    fingerprints = {name: sha256_file(path) for name, path in sources.items()}
    if len(sources) == 2 and fingerprints["train"] == fingerprints["validation"]:
        raise ValueError("训练与验证使用了相同的 Parquet 文件")
    settings = {
        "format_version": 1, "source_sha256": fingerprints,
        "tokenizer_sha256": sha256_file(tokenizer_path), "max_seq_len": max_seq_len,
        "split_method": "separate_files" if validation_path is not None else "conversation_sha256_validation_2pct",
    }

    tokenizer, ids = load_sft_tokenizer(tokenizer_path)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.with_name(output_dir.name + ".sft-building")
    with FileLock(str(staging) + ".lock"):
        if output_dir.exists() and any(output_dir.iterdir()):
            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            if any(manifest.get(key) != value for key, value in settings.items()):
                raise ValueError(f"已有 SFT 缓存与输入或配置不符。可使用新的 --output-dir：{output_dir}")
            verify_cache(output_dir, manifest)
            return manifest

        # 中断后重跑会在相同的暂存文件中重新编码。锁覆盖检查、写入与发布全过程。
        staging.mkdir(exist_ok=True)
        stats = {split: Counter() for split in SPLITS}
        heldout_digests = set()
        with ExitStack() as stack:
            writers = {
                split: (stack.enter_context((staging / f"{split}.tokens").open("wb")),
                        stack.enter_context((staging / f"{split}.index").open("wb")))
                for split in SPLITS
            }
            counts = {}
            for name, source in sources.items():
                split = name if validation_path is not None else None
                counts[name] = _write_source(source, split, writers, stats, tokenizer, ids,
                                             max_seq_len, heldout_digests)

        for split, counters in stats.items():
            if not counters["target_tokens"]:
                raise ValueError(f"{split} 没有有效标签。小规模测试可用 --validation 指定独立的带答案对话")
        files_sha256 = {path.name: sha256_file(path) for split in SPLITS for path in
                        (staging / f"{split}.tokens", staging / f"{split}.index")}
        manifest = {**settings, "vocab_size": tokenizer.get_vocab_size(), "inputs": counts,
                    "splits": stats, "files_sha256": files_sha256}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # 父目录相同，因此两个集合与清单可作为一个目录原子发布。
        if output_dir.is_dir():
            output_dir.rmdir()  # 兼容调用方预先建立的空输出目录。
        staging.rename(output_dir)
        return manifest


class SFTDataset(torch.utils.data.Dataset):
    """从两个只读映射取单条变长样本，按相邻位置构造 input_ids 与 labels。"""

    def __init__(self, directory: Path, split: str):
        if split not in SPLITS:
            raise ValueError(f"未知的 SFT 集合：{split}")
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["format_version"] != 1:
            raise ValueError("不支持此 SFT 缓存格式")
        self.max_seq_len = manifest["max_seq_len"]
        stats = manifest["splits"][split]
        self.tokens = np.memmap(directory / f"{split}.tokens", mode="r", dtype="<u2")
        self.index = np.memmap(directory / f"{split}.index", mode="r", dtype=INDEX_DTYPE)
        if len(self.tokens) != stats["tokens"] or len(self.index) != stats["samples"] or self.index[0]["offset"] != 0:
            raise ValueError(f"{split} 缓存长度或索引损坏")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        start, prefix = map(int, self.index[idx])
        stop = int(self.index[idx + 1]["offset"]) if idx + 1 < len(self) else len(self.tokens)
        if not (start < stop <= len(self.tokens) and 1 <= prefix < stop - start <= self.max_seq_len + 1):
            raise ValueError(f"SFT 样本 {idx} 的索引或目标范围损坏")
        ids = torch.from_numpy(self.tokens[start:stop].astype(np.int64))
        labels = ids[1:].clone()
        labels[:prefix - 1] = IGNORE
        return ids[:-1], labels


def collate_batch(samples):
    """右侧补齐至本批次最长序列，因果注意力下右侧补齐不影响已有文本。"""
    inputs, labels = zip(*samples)
    return (pad_sequence(inputs, batch_first=True, padding_value=0),
            pad_sequence(labels, batch_first=True, padding_value=IGNORE))


def main():
    parser = argparse.ArgumentParser(description="使用预训练分词器准备多轮 SFT 语料")
    parser.add_argument("--train", type=Path, default=ROOT / "data/raw/sft_small.parquet")
    parser.add_argument("--validation", type=Path, help="独立的带答案验证集。默认按对话哈希留出约 2%%")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "outputs/tokenizer/tokenizer.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/sft")
    parser.add_argument("--max-seq-len", type=int, default=512)
    args = parser.parse_args()
    result = prepare_data(args.train, args.validation, args.tokenizer, args.output_dir, args.max_seq_len)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"SFT 数据目录：{args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
