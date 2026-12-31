"""Atman 模型的结构参数与校验规则。"""

from dataclasses import dataclass, fields
import math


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
