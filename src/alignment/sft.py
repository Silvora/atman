"""启动通用或专项指令微调，单机多卡由 torchrun 分发。"""

import argparse
import json
import os
from pathlib import Path
import sys

from ..pretraining.pretrain import gpu_ids

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sft_s.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gpus", type=gpu_ids, help="CUDA 显卡编号，如 1 或 0,1")
    group.add_argument("--device", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--prepare-only", action="store_true", help="只准备当前配置的对话数据")
    args = parser.parse_args()
    config_path = (ROOT / args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    launched = "LOCAL_RANK" in os.environ
    if args.gpus:
        if launched:
            parser.error("外部 torchrun 请使用 CUDA_VISIBLE_DEVICES 选卡")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and not set(args.gpus) <= {v.strip() for v in visible.split(",")}:
            parser.error(f"显卡编号超出当前 CUDA_VISIBLE_DEVICES={visible}")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpus)

    import torch
    import torch.distributed as dist
    from .data import prepare_data, verify_cache

    device = args.device or ("cuda" if args.gpus or torch.cuda.is_available() else "cpu")
    stage = config.get("stage", "sft")
    if stage not in ("sft", "targeted_sft"):
        parser.error(f"未知的训练阶段 {stage}")
    targeted = stage == "targeted_sft"
    if not args.prepare_only:
        initial = config["parent_checkpoint" if targeted else "base_checkpoint"]
        if not (ROOT / initial).is_file():
            parser.error(f"找不到起始检查点 {initial}")
        if device == "cuda" and (not torch.cuda.is_available()
                                 or (args.gpus and len(args.gpus) != torch.cuda.device_count())):
            parser.error("当前环境无法使用所选 CUDA 显卡，请检查编号和 PyTorch 环境")
        if device == "mps" and not torch.backends.mps.is_available():
            parser.error("当前环境没有可用的 MPS 设备")
    # 单个父进程完成编码后，再启动训练进程。数据准备耗时不会计入 DDP 等待时间。
    if not launched:
        directory = ROOT / config["data_dir"]
        print(f"准备并校验 SFT 数据 {directory}", flush=True)
        if targeted:
            if not (ROOT / config["target_source"]).is_file():
                parser.error(f"找不到专项对话数据 {config['target_source']}")
            if not (directory / "manifest.json").is_file():
                parser.error(f"找不到通用 SFT 缓存 {directory}，请先运行 bash scripts/sft.sh prepare")
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            verify_cache(directory, manifest)
            from .targeted_data import load_targeted
            from .targeted_training import training_steps
            parent = ROOT / config["parent_checkpoint"]
            width = manifest["max_seq_len"]
            if parent.is_file():
                parent_state = torch.load(parent, weights_only=True, map_location="cpu", mmap=True)
                width = parent_state["model_config"]["max_seq_len"]
                del parent_state
            windows = load_targeted(ROOT / config["target_source"], ROOT / config["tokenizer"], width,
                                    directory.parent / "sft_targeted", verify=True)
            print(f"专项样本 {len(windows):,} | 总更新步数 {training_steps(config, len(windows)):,}", flush=True)
            del windows
        else:
            source = config.get("validation_source")
            manifest = prepare_data(ROOT / config["train_source"], ROOT / source if source else None,
                                    ROOT / config["tokenizer"], directory, config["max_seq_len"])
        for split in ("train", "validation"):
            counts = manifest["splits"][split]
            print(f"{split} 就绪 | 对话 {counts['conversations']:,} | 样本 {counts['samples']:,} "
                  f"| 监督 token {counts['target_tokens']:,}", flush=True)
    if args.prepare_only:
        if launched:
            parser.error("请在单个进程下运行 --prepare-only")
        return
    if args.gpus and len(args.gpus) > 1:
        os.execv(sys.executable, [
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            f"--nproc-per-node={len(args.gpus)}", "--module", "src.alignment.sft",
            "--config", str(config_path), "--device", "cuda",
        ])

    if targeted:
        from .targeted_training import run
    else:
        from .training import run

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if device == "cuda":
        target = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(target)
    else:
        target = torch.device(device)
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
    if world_size > 1:
        if device == "mps":
            parser.error("MPS 仅支持单进程训练")
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
    try:
        run(config, target, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
