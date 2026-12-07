"""用预训练检查点做文本续写，每次输入独立编码。"""

import argparse
import math
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from ..model import AtmanLM, ModelConfig
from .training import sha256_file


def load_model(size, device):
    directory = Path(__file__).resolve().parents[2] / "outputs" / "checkpoints" / f"pretrain_{size}"
    checkpoint = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
    tokenizer_path = directory / "tokenizer.json"
    if sha256_file(tokenizer_path) != checkpoint["tokenizer_sha256"]:
        raise ValueError("检查点和分词器的指纹不一致")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = AtmanLM(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    return model.eval().to(device), tokenizer


@torch.inference_mode()
def complete(model, tokenizer, prompt, max_new_tokens, temperature):
    device = next(model.parameters()).device
    eos = tokenizer.token_to_id("<|eos|>")
    ids = [tokenizer.token_to_id("<|bos|>"), *tokenizer.encode(prompt, add_special_tokens=False).ids]
    generated = []
    for _ in range(max_new_tokens):
        # 与预训练生成样本使用同一滑动窗口，每步只看最近的上下文。
        context = torch.tensor([ids[-model.config.max_seq_len:]], device=device)
        logits = model(context)[0, -1].float()
        if temperature == 0:
            token = logits.argmax().item()
        else:
            scores, candidates = logits.topk(40)
            probabilities = torch.softmax((scores - scores.max()) / temperature, dim=0)
            token = candidates[torch.multinomial(probabilities, 1)].item()
        if token == eos:
            break
        ids.append(token)
        generated.append(token)
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", nargs="?", choices=("s", "m"), default="s")
    parser.add_argument("--prompt", help="只续写一次；省略时可连续输入")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="每次最多生成的 token 数，默认 128")
    parser.add_argument("--temperature", type=float, default=0.8, help="采样温度，0 表示贪心解码")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), help="默认优先使用可用 GPU")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("生成长度须为正整数，温度须为非负有限数")
    device = args.device
    if device is None:
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        model, tokenizer = load_model(args.size, device)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"加载模型失败：{exc}\n")
    if args.prompt is not None:
        print(complete(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature))
        return

    # 避免粘贴时的无效字节中断整场交互。
    sys.stdin.reconfigure(errors="replace")
    print(f"{args.size.upper()} 文本续写 | {device} | 上下文 {model.config.max_seq_len} token | 输入 /quit 退出")
    try:
        while True:
            prompt = input("开头> ")
            if prompt.strip() == "/quit":
                break
            if prompt.strip():
                text = complete(model, tokenizer, prompt, args.max_new_tokens, args.temperature)
                print("续写>", text if text else "（没有生成可显示的文字）")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
