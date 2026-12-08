"""用通用 SFT 的对话格式编码专项语料，仅监督最后一条助手回复。"""

import hashlib
import json
from pathlib import Path

from filelock import FileLock
import numpy as np

import pyarrow.parquet as pq

from .data import INDEX_RECORD, SFTDataset, _conversation, _examples, load_sft_tokenizer
from ..pretraining.data import sha256_file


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
