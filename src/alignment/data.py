"""通用与专项 SFT 的对话编码、磁盘缓存和批处理。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import unicodedata
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from filelock import FileLock
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence

from ..pretraining.data import SPECIAL_TOKENS, sha256_file


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation")
IGNORE = -100
# 每个索引记录两个位置：完整序列在 token 文件的起点、首个监督 token 在序列内的位置。
INDEX_DTYPE = np.dtype([("offset", "<u8"), ("prefix", "<u4")])
INDEX_RECORD = struct.Struct("<QI")
SPLIT_METHOD = "conversation_sha256_validation_2pct"


def identity_text(text):
    """归一化副本只用于判重，训练仍使用原始正文。"""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def dialogue_identity(turns):
    serialized = json.dumps([(role, identity_text(text)) for role, text in turns],
                            ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(serialized).digest()


def dialogue_digest(turns):
    serialized = json.dumps(turns, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(serialized).digest()


def preference_identity(messages, chosen, rejected):
    prompt = dialogue_identity((message["role"], message["content"]) for message in messages)
    answers = tuple(hashlib.sha256(identity_text(answer).encode()).digest()
                    for answer in (chosen, rejected))
    return prompt, *answers


def is_validation(digest):
    return int.from_bytes(digest[:8], "big") < 2**64 * 2 // 100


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
    seen = set()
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
            identity = dialogue_identity(turns)
            if identity in seen:
                counts["duplicate_conversations"] += 1
                continue
            if explicit_split == "validation":
                heldout_digests.add(identity)
            if explicit_split == "train" and identity in heldout_digests:
                counts["validation_overlap"] += 1
                continue
            seen.add(identity)
            split = explicit_split
            if split is None:
                split = "validation" if is_validation(dialogue_digest(turns)) else "train"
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


def publish_cache(staging, output_dir, previous):
    """保留旧缓存直到新缓存发布成功，供已有进程继续读取其文件映射。"""
    if previous.exists() and not output_dir.exists():
        previous.rename(output_dir)
    if previous.exists():
        shutil.rmtree(previous)
    if output_dir.exists():
        output_dir.rename(previous)
    try:
        staging.rename(output_dir)
    except OSError:
        if previous.exists():
            previous.rename(output_dir)
        raise
    if previous.exists():
        shutil.rmtree(previous)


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
        "split_method": "separate_files" if validation_path is not None else SPLIT_METHOD,
        "deduplicate_conversations": "nfkc_whitespace_v1",
    }
    tokenizer, ids = load_sft_tokenizer(tokenizer_path)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.with_name(output_dir.name + ".sft-building")
    previous = output_dir.with_name(output_dir.name + ".sft-previous")
    with FileLock(str(staging) + ".lock"):
        if previous.exists() and not output_dir.exists():
            previous.rename(output_dir)
        if output_dir.exists() and any(output_dir.iterdir()):
            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            differences = {key for key, value in settings.items() if manifest.get(key) != value}
            if not differences:
                verify_cache(output_dir, manifest)
                if previous.exists():
                    shutil.rmtree(previous)
                return manifest
            # 只替换完整的已知缓存，保留目录中可能由用户放入的其他文件。
            expected = {f"{split}.{ext}" for split in SPLITS for ext in ("tokens", "index")}
            if (set(manifest.get("files_sha256", {})) != expected or output_dir.is_symlink()
                    or {p.name for p in output_dir.iterdir()} != expected | {"manifest.json"}):
                raise ValueError(f"SFT 缓存目录含未知文件或结构不完整，未覆盖：{output_dir}")
            print(f"SFT 输入或配置已更新，将重新编码 {output_dir}", flush=True)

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
        publish_cache(staging, output_dir, previous)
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


# 专项对话编码与缓存

def _windows(path, tokenizer, ids, max_seq_len):
    """分批编码，完整保留最后一条助手回复及结束符。"""
    row_number = 0
    with pq.ParquetFile(path) as parquet:
        if "messages" not in parquet.schema_arrow.names:
            raise ValueError(f"{path} 缺少 messages 列")
        for batch in parquet.iter_batches(batch_size=128, columns=["messages"]):
            conversations = []
            texts = []
            for messages in batch.column(0).to_pylist():
                row_number += 1
                turns, reason = _conversation(messages)
                if reason:
                    raise ValueError(f"{path} 第 {row_number} 条对话无效：{reason}")
                # 专项样本依赖最后一个参考答案。拒绝空消息和尾部无答案的请求。
                if len(turns) != len(messages):
                    raise ValueError(f"{path} 第 {row_number} 条含空消息或结尾缺少助手答案")
                conversations.append(turns)
                texts.extend(content for _, content in turns)
            encodings = iter(tokenizer.encode_batch(texts, add_special_tokens=False))
            for turns in conversations:
                yield from _examples(turns, encodings, ids, max_seq_len, final_only=True)


class TargetedDataset(SFTDataset):
    """整数下标只分配一条样本，兼容此前列表的负下标和显式切片。"""

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        return super().__getitem__(idx + len(self) if idx < 0 else idx)


def _build_cache(directory, path, tokenizer_path, settings):
    tokenizer, ids = load_sft_tokenizer(tokenizer_path)
    samples = tokens = targets = 0
    with (directory / "train.tokens").open("wb") as data, (directory / "train.index").open("wb") as index:
        for chunk, prefix in _windows(path, tokenizer, ids, settings["max_seq_len"]):
            index.write(INDEX_RECORD.pack(tokens, prefix))
            data.write(np.asarray(chunk, dtype="<u2").tobytes())
            samples += 1
            tokens += len(chunk)
            targets += len(chunk) - prefix
    if not samples:
        raise ValueError(f"{path} 没有专项训练样本")
    if sha256_file(path) != settings["source_sha256"] or sha256_file(tokenizer_path) != settings["tokenizer_sha256"]:
        raise ValueError("编码期间专项 Parquet 或词表已更改，请重新准备")
    manifest = {**settings, "splits": {"train": {"samples": samples, "tokens": tokens, "target_tokens": targets}},
                "files_sha256": {name: sha256_file(directory / name) for name in ("train.tokens", "train.index")}}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_targeted(path: Path, tokenizer_path: Path, max_seq_len: int, cache_dir=None, *, verify=False):
    """返回与通用 SFT 相同的只读映射，每次取样才创建本条的 tensors。"""
    if type(max_seq_len) is not int or not 1 <= max_seq_len < 2**32:
        raise ValueError("专项数据的 max_seq_len 必须是可用 uint32 表示的正整数")
    path = Path(path)
    tokenizer_path = Path(tokenizer_path)
    root = Path(cache_dir) if cache_dir is not None else path.parent / ".sft-target-cache"
    root.mkdir(parents=True, exist_ok=True)
    settings = {"format_version": 1, "target_encoding": "final_assistant_v1",
                "source_sha256": sha256_file(path), "tokenizer_sha256": sha256_file(tokenizer_path),
                "max_seq_len": max_seq_len}
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    destination = root / key

    if not destination.exists():
        with FileLock(str(destination) + ".lock"):
            if not destination.exists():
                # 固定暂存目录使 SIGKILL 后重试直接覆盖未完成的文件。
                staged = root / (key + ".building")
                staged.mkdir(exist_ok=True)
                _build_cache(staged, path, tokenizer_path, settings)
                staged.rename(destination)
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    if any(manifest.get(k) != v for k, v in settings.items()):
        raise ValueError(f"专项缓存与输入指纹不匹配：{destination}")
    if verify:
        for name in ("train.tokens", "train.index"):
            if sha256_file(destination / name) != manifest["files_sha256"][name]:
                raise ValueError(f"专项缓存校验失败：{destination / name}")
    return TargetedDataset(destination, "train")


if __name__ == "__main__":
    main()
