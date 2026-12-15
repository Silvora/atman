"""S、M 共用的惰性加载推理接口。纯计算路径无需导入 PyTorch。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = "你叫 Atman，是小型中文语言模型。你只处理文本，能问答、改写和提取信息。"


class ContextOverflow(ValueError):
    pass


def fit_history(messages, tokenizer, ids, budget):
    """按真实 token 数保留系统消息、当前问题和能容纳的最近完整轮次。"""
    from ..alignment.evaluate import encode_history

    start = int(messages[0]["role"] == "system")
    current = messages[:start] + messages[-1:]
    remaining = budget - len(encode_history(current, tokenizer, ids))
    if remaining < 0:
        raise ContextOverflow("当前问题过长，请缩短输入。")
    first = len(messages) - 1
    while first >= start + 2:
        pair = messages[first - 2:first]
        # encode_history 在首尾添加 BOS 和 assistant，分段时只计一次。
        cost = len(encode_history(pair, tokenizer, ids)) - 2
        if cost > remaining:
            break
        first -= 2
        remaining -= cost
    return messages[:start] + messages[first:]


class Inference:
    def __init__(self, size="m", checkpoint=None, device=None, max_new_tokens=128):
        if size not in ("s", "m") or not 1 <= max_new_tokens < 512:
            raise ValueError("规格应为 s 或 m，生成上限应在 1 到 511 之间。")
        self.size = size
        self.path = Path(checkpoint) if checkpoint else ROOT / f"outputs/checkpoints/rl_{size}/best.pt"
        self.device = device
        self.limit = max_new_tokens
        self.model = None

    def _load(self):
        if not self.path.is_file():
            raise FileNotFoundError(f"找不到模型权重 {self.path}")
        import torch
        from ..alignment.data import load_sft_tokenizer
        from ..alignment.evaluate import TOKENIZER
        from ..model import AtmanLM, ModelConfig
        from ..pretraining.data import sha256_file

        state = torch.load(self.path, map_location="cpu", mmap=True, weights_only=True)
        spec = ModelConfig(**state["model_config"])
        if spec.size != self.size or state["tokenizer_sha256"] != sha256_file(TOKENIZER):
            raise ValueError("权重与模型规格或分词器不匹配。")
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.tokenizer, self.ids = load_sft_tokenizer(TOKENIZER)
        model = AtmanLM(spec)
        model.load_state_dict(state["model"])
        self.model = model.eval().to(self.device)

    def __call__(self, messages, *, limit=None, cancel=None):
        if self.model is None:
            self._load()
        from ..alignment.evaluate import evaluate_batch

        limit = self.limit if limit is None else limit
        budget = self.model.config.max_seq_len - limit
        history = fit_history(messages, self.tokenizer, self.ids, budget)
        row, = evaluate_batch([{"messages": history}], self.model, self.tokenizer,
                              self.ids, limit, self.device, cancel=cancel)
        return {k: row[k] for k in ("answer", "stopped", "stop_reason")}
