"""S、M 共用的惰性加载推理接口。纯计算路径无需导入 PyTorch。"""

from pathlib import Path

from .context import fit_history

ROOT = Path(__file__).resolve().parents[2]


def add_inference_options(parser):
    parser.add_argument('--distilled-tools', action='store_true', help='仅 /auto 使用对应的蒸馏 best.pt')
    parser.add_argument('--int8', action='store_true', help='仅 CPU：动态量化 Transformer 线性层')


def tool_inference(size, device, *, int8=False):
    from ..utils.training_config import DISTILL_CONFIG, load_config
    config = load_config(ROOT / DISTILL_CONFIG, size)
    return Inference(size, ROOT / config['output_dir'] / 'best.pt', device, int8=int8, stage='distill')


class Inference:
    last_only = True

    def __init__(self, size="m", checkpoint=None, device=None, max_new_tokens=128, *, int8=False, stage=None):
        if size not in ("s", "m") or not 1 <= max_new_tokens < 512:
            raise ValueError("规格应为 s 或 m，生成上限应在 1 到 511 之间。")
        self.size = size
        self.path = Path(checkpoint) if checkpoint else ROOT / f"outputs/checkpoints/rl_{size}/best.pt"
        if int8 and device not in ('cpu', None):
            raise ValueError('动态 INT8 仅支持 CPU。')
        self.device = 'cpu' if int8 else device
        self.int8 = int8
        self.stage = stage
        self.limit = max_new_tokens
        self.model = None

    @property
    def context_length(self):
        # 未加载时不为查询服务状态反序列化数百 MB 权重。
        return self.model.config.max_seq_len if self.model is not None else None

    def load(self):
        """允许评测在计时前加载一次；普通对话仍按需加载。"""
        if self.model is not None:
            return
        if not self.path.is_file():
            raise FileNotFoundError(f"找不到模型权重 {self.path}")
        import torch
        from ..alignment.data import load_sft_tokenizer
        from ..utils.generation import TOKENIZER
        from ..model import AtmanLM, ModelConfig
        from ..pretraining.data import sha256_file

        state = torch.load(self.path, map_location="cpu", mmap=True, weights_only=True)
        if self.stage and state.get('stage') != self.stage:
            raise ValueError('所选权重不属于预期的训练阶段。')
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
        self.metadata = {key: state.get(key) for key in ("stage", "step", "tokenizer_sha256")}
        self.data_format = state.get('data_format')
        model.eval().to(self.device)
        if self.int8:
            # 只处理 Transformer 内部的线性层，词嵌入与输出投影继续共享浮点权重。
            if torch.backends.quantized.engine == 'none':
                raise RuntimeError('当前 PyTorch 不支持 CPU 动态量化。')
            # 注意力投影和 FFN 输出含敏感离群值；只量化每层的门控与上投影。
            qconfig = torch.ao.quantization.per_channel_dynamic_qconfig
            layers = {f'{i}.feed_forward.{name}': qconfig for i in range(len(model.blocks))
                      for name in ('gate', 'up')}
            torch.ao.quantization.quantize_dynamic(model.blocks, layers, dtype=torch.qint8, inplace=True)
        self.metadata['precision'] = 'dynamic-int8' if self.int8 else 'fp32'
        self.model = model

    def __call__(self, messages, *, limit=None, cancel=None):
        self.load()
        from ..utils.generation import evaluate_batch

        if self.data_format == 'mixed-v2' and len(messages) == 2:
            import json
            from ..agents.prompts import AUTO, local_history
            if messages[0] == {'role': 'system', 'content': AUTO}:
                messages = local_history(messages, json.loads(messages[1]['content'])['可用工具'])
        limit = self.limit if limit is None else limit
        budget = self.model.config.max_seq_len - limit
        history = fit_history(messages, self.tokenizer, self.ids, budget)
        row, = evaluate_batch([{"messages": history}], self.model, self.tokenizer,
                              self.ids, limit, self.device, cancel=cancel, last_only=self.last_only)
        return {k: row[k] for k in ("answer", "stopped", "stop_reason", "generated_tokens")}


def bounded_generate(generate, messages, limit, cancel):
    """复用 Web 绑定的生成上限，同时支持仅接收 messages 的自定义适配器。"""
    from functools import partial

    target = generate.func if isinstance(generate, partial) else generate
    if isinstance(target, Inference):
        configured = generate.keywords.get("limit", target.limit) if isinstance(generate, partial) else target.limit
        return generate(messages, limit=min(limit, configured), cancel=cancel)
    return generate(messages)
