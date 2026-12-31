"""按模型规格读取各训练阶段的 JSON 配置。"""

import json
from pathlib import Path


PRETRAIN_CONFIG = Path("configs/pretrain.json")
SFT_CONFIG = Path("configs/sft.json")
DPO_CONFIG = Path("configs/dpo.json")
RL_CONFIG = Path("configs/rl.json")
DISTILL_CONFIG = Path("configs/distill.json")


def load_config(path: Path, model_size: str) -> dict:
    """选择指定规格，直接传入的单模型配置也可读取。"""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} 的配置必须是 JSON 对象")
    if "model_size" in config:
        return config
    settings = config.get(model_size)
    if not isinstance(settings, dict):
        raise ValueError(f"{path} 缺少规格 {model_size} 的配置对象")
    return {**settings, "model_size": model_size}
