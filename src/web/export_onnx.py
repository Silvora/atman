"""把 S 或 M 的最佳权重导出到 web/models，供浏览器本地推理。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
from torch import nn

from ..model import AtmanLM, ModelConfig
from ..utils.training_config import DISTILL_CONFIG, DPO_CONFIG, PRETRAIN_CONFIG, RL_CONFIG, SFT_CONFIG, load_config


ROOT = Path(__file__).resolve().parents[2]
WEB_PREFIXES = {
    "pretrain": "",
    "sft": "sft-",
    "targeted_sft": "sft-multitask-",
    "dpo": "dpo-",
    "rl": "rl-",
    "distill": "distill-",
}
TRAINING_CONFIGS = {
    "pretrain": PRETRAIN_CONFIG,
    "sft": SFT_CONFIG,
    "targeted_sft": SFT_CONFIG,
    "dpo": DPO_CONFIG,
    "rl": RL_CONFIG,
    "distill": DISTILL_CONFIG,
}


class NextToken(nn.Module):
    """前缀可变长，只投影最后一个位置，得到下一个 token 的词表分数。"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        hidden = self.model.token_embedding(input_ids)
        for block in self.model.blocks:
            hidden = block(hidden)
        return self.model.lm_head(self.model.final_norm(hidden[:, -1]))


def export(size, stage="pretrain"):
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError("缺少 ONNX 导出依赖，请先执行 python -m pip install -r requirements.txt") from exc

    training = load_config(ROOT / TRAINING_CONFIGS[stage], size)
    directory = ROOT / training["output_dir"]
    with (directory / "best.pt").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    if config.size != size or checkpoint["step"] < 1:
        raise ValueError("所选模型尚无已训练的 best.pt")
    checkpoint_stage = checkpoint.get("stage", "pretrain")
    if stage == "sft" and checkpoint_stage == "targeted_sft":
        stage = checkpoint_stage
    if checkpoint_stage != stage:
        raise ValueError("检查点的训练阶段与所选阶段不一致")
    tokenizer = directory / "tokenizer.json" if stage == "pretrain" else ROOT / "outputs/tokenizer/tokenizer.json"
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != checkpoint["tokenizer_sha256"]:
        raise ValueError("训练检查点和 tokenizer.json 的指纹不一致")
    model = AtmanLM(config).eval()
    model.load_state_dict(checkpoint["model"])
    del checkpoint["model"]
    torch.set_num_threads(min(4, torch.get_num_threads()))
    wrapper = NextToken(model).eval()

    parent = ROOT / "web" / "models"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / f"{WEB_PREFIXES[stage]}{size}"
    if destination.exists():
        raise FileExistsError(f"已存在 {destination}；如需更换模型，请先移走这个目录")
    with tempfile.TemporaryDirectory(dir=parent, prefix=f".export-{size}-") as tmp:
        package = Path(tmp) / size
        package.mkdir()
        onnx_path = package / "model.onnx"
        torch.onnx.export(
            wrapper, (torch.tensor([[1, 5, 42]], dtype=torch.long),), str(onnx_path),
            input_names=["input_ids"], output_names=["logits"], opset_version=17,
            dynamic_axes={"input_ids": {1: "length"}}, do_constant_folding=False, dynamo=False,
        )
        onnx.checker.check_model(str(onnx_path))
        # 不同长度可同时检验动态因果掩码、RoPE 和最后一个位置的索引。
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        runtime = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
        generator = torch.Generator().manual_seed(42)
        with torch.inference_mode():
            for length in (1, 7, config.max_seq_len):
                ids = torch.randint(config.vocab_size, (1, length), generator=generator)
                expected = model(ids)[:, -1]
                actual, = runtime.run(["logits"], {"input_ids": ids.numpy()})
                torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=3e-4, atol=3e-4)

        shutil.copyfile(tokenizer, package / "tokenizer.json")
        special = {item["content"]: item["id"] for item in json.loads(tokenizer.read_bytes())["added_tokens"]}
        metadata = {"model": size.upper(), "stage": stage, "context_length": config.max_seq_len,
                    "vocab_size": config.vocab_size, "step": checkpoint["step"],
                    "checkpoint_sha256": digest, "tokenizer_sha256": checkpoint["tokenizer_sha256"],
                    "bos_token_id": special["<|bos|>"], "eos_token_id": special["<|eos|>"]}
        if stage != "pretrain":
            for token in ("system", "user", "assistant", "end"):
                metadata[f"{token}_token_id"] = special[f"<|{token}|>"]
        if stage in ("targeted_sft", "dpo", "rl", "distill"):
            metadata["parent_step"] = checkpoint["parent_step"]
        (package / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        package.rename(destination)
    print(f"{size.upper()} 已发布到 {destination}，训练步数 {checkpoint['step']:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("s", "m"))
    parser.add_argument("--stage", choices=tuple(WEB_PREFIXES), default="pretrain",
                        help="选择预训练、SFT、DPO、强化学习或蒸馏的最佳权重")
    args = parser.parse_args()
    try:
        export(args.size, args.stage)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"导出失败：{exc}\n")
