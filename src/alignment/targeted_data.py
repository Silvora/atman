"""用通用 SFT 的对话格式编码专项语料，仅监督最后一条助手回复。"""

from pathlib import Path

import pyarrow.parquet as pq
import torch

from .data import IGNORE, _conversation, _examples, load_sft_tokenizer


def load_targeted(path: Path, tokenizer_path: Path, max_seq_len: int):
    """返回变长的 (输入, 下一 token 标签) 窗口，供小规模专项数据混训。"""
    if type(max_seq_len) is not int or max_seq_len < 1:
        raise ValueError("专项数据的 max_seq_len 必须是正整数")
    tokenizer, ids = load_sft_tokenizer(tokenizer_path)
    samples = []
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
                for chunk, prefix in _examples(turns, encodings, ids, max_seq_len, final_only=True):
                    tokens = torch.tensor(chunk, dtype=torch.long)
                    labels = tokens[1:].clone()
                    labels[:prefix - 1] = IGNORE
                    samples.append((tokens[:-1], labels))
    if not samples:
        raise ValueError(f"{path} 没有专项训练样本")
    return samples
