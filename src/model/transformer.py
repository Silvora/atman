"""Atman 的两档因果 Transformer；本模块只计算 logits，不移动训练标签。"""

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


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

    def forward(self, values: torch.Tensor, offset: int = 0) -> torch.Tensor:
        length = values.shape[-2]
        cosine = self.cosine[offset:offset + length].float()
        sine = self.sine[offset:offset + length].float()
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

    def forward(self, hidden: torch.Tensor, cache=None) -> torch.Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden).view(batch, length, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        offset = cache[0].shape[-2] if cache else 0
        query = self.rotary(query.transpose(1, 2), offset)
        key = self.rotary(key.transpose(1, 2), offset)
        value = value.transpose(1, 2)
        if cache is not None:
            if cache:
                key = torch.cat((cache[0], key), dim=-2)
                value = torch.cat((cache[1], value), dim=-2)
            cache[:] = [key, value]
        # 增量解码时只有一个新查询，已有键都在其左侧；不能使用左上角三角掩码。
        attended = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=not offset)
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

    def forward(self, hidden: torch.Tensor, cache=None) -> torch.Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden), cache)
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

    @torch.inference_mode()
    def decode(self, tokens, cache):
        """首次传入完整提示，此后每次只追加一个 token。缓存属于调用方，不能跨请求复用。"""
        if self.training or tokens.ndim != 2 or tokens.size(1) == 0 or len(cache) != len(self.blocks):
            raise ValueError('增量推理需要 eval 模式、非空输入及逐层缓存')
        offset = cache[0][0].size(-2) if cache[0] else 0
        if (offset and tokens.size(1) != 1) or offset + tokens.size(1) > self.config.max_seq_len:
            raise ValueError('每次只能追加一个 token，且不能超出上下文长度')
        hidden = self.token_embedding(tokens)
        for block, layer in zip(self.blocks, cache):
            hidden = block(hidden, layer)
        return self.lm_head(self.final_norm(hidden[:, -1]))
