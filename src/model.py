"""Atman 的两档因果 Transformer；本模块只计算 logits，不移动训练标签。"""

from dataclasses import dataclass, fields
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    size: str = "s"
    vocab_size: int = 8192
    num_layers: int = 8
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_heads: int = 8
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    @classmethod
    def from_size(cls, size: str, *, max_seq_len: int = 512) -> "ModelConfig":
        """读取旧版只有 model_size 的配置时，沿用当时的固定规格。"""
        if not isinstance(size, str):
            raise ValueError("model_size 必须是 s 或 m。")
        size = size.lower()
        specifications = {"s": (8, 512, 1408, 8), "m": (12, 768, 2048, 12)}
        if size not in specifications:
            raise ValueError("模型规格只能是 s 或 m。")
        layers, width, feed_forward, heads = specifications[size]
        return cls(
            size=size,
            num_layers=layers,
            hidden_size=width,
            intermediate_size=feed_forward,
            num_heads=heads,
            max_seq_len=max_seq_len,
        )

    @classmethod
    def from_pretrain_config(cls, config: dict) -> "ModelConfig":
        if "model" not in config:
            return cls.from_size(config["model_size"], max_seq_len=config["sequence_length"])
        model = config["model"]
        expected = {field.name for field in fields(cls)} - {"size", "max_seq_len"}
        if not isinstance(model, dict) or set(model) != expected:
            raise ValueError(f"model 必须包含以下规格字段：{', '.join(sorted(expected))}")
        return cls(size=config["model_size"], max_seq_len=config["sequence_length"], **model)

    def __post_init__(self) -> None:
        if self.size not in ("s", "m"):
            raise ValueError("模型规格只能是 s 或 m。")
        for name in ("num_layers", "hidden_size", "intermediate_size", "num_heads", "max_seq_len"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 必须是正整数。")
        if self.hidden_size % self.num_heads or (self.hidden_size // self.num_heads) % 2:
            raise ValueError("hidden_size 须能被 num_heads 整除，且 RoPE 要求每个头的维度为偶数。")
        if type(self.vocab_size) is not int or self.vocab_size != 8192:
            raise ValueError("S/M 模型固定使用 8192 大小的词表。")
        for name in ("rope_theta", "norm_eps"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是有限正数。")


class RMSNorm(nn.Module):
    """先用 FP32 计算尺度，再还原输入精度，降低混合精度下的溢出风险。"""

    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        normalized = hidden.float()
        normalized = normalized * torch.rsqrt(normalized.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(hidden.dtype)


class RotaryPosition(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float) -> None:
        super().__init__()
        frequencies = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.arange(max_seq_len, dtype=torch.float32)[:, None] * frequencies[None, :]
        # 缓存由配置重建，不计入模型权重，也不增加可训练参数。
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        length = values.shape[-2]
        cosine = self.cosine[:length].float()
        sine = self.sine[:length].float()
        even = values[..., 0::2].float()
        odd = values[..., 1::2].float()
        rotated = torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1)
        return rotated.flatten(-2).to(values.dtype)


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.output = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.rotary = RotaryPosition(self.head_dim, config.max_seq_len, config.rope_theta)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden).view(batch, length, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query = self.rotary(query.transpose(1, 2))
        key = self.rotary(key.transpose(1, 2))
        value = value.transpose(1, 2)
        # 因果遮罩由 SDPA 实现；具体内核取决于设备和 PyTorch。
        attended = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=True)
        return self.output(attended.transpose(1, 2).contiguous().view(batch, length, width))


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.attention = CausalAttention(config)
        self.feed_forward_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden))
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))


class AtmanLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        # 跳过共享的输出层，让同一份词向量只被本初始化逻辑写入一次。
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)) and module is not self.lm_head:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids 应是非空的 [batch, sequence] 二维张量。")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("输入长度超过模型配置的 max_seq_len。")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids 必须使用 int32 或 int64 编号。")
        hidden = self.token_embedding(input_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return self.final_norm(hidden)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self._hidden_states(input_ids))

    def next_token_logits(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """只投影每行的最后一个有效位置，避免为整个前缀计算词表分数。"""
        hidden = self._hidden_states(input_ids)
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        return self.lm_head(hidden[rows, positions])
