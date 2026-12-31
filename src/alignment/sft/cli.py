"""启动指令微调，单机多卡由 torchrun 分发。"""

import argparse
import os
from pathlib import Path
import sys

from ...pretraining.pretrain import gpu_ids
from ...utils.training_config import SFT_CONFIG, load_config

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SFT_CONFIG)
    parser.add_argument("--model", choices=("s", "m"), default="s", help="选择 SFT 的模型规格")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gpus", type=gpu_ids, help="CUDA 显卡编号，如 1 或 0,1")
    group.add_argument("--device", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--prepare-only", action="store_true", help="只准备当前配置的对话数据")
    parser.add_argument("--dry-run", action="store_true", help="校验 SFT 数据和检查点，执行验证前向")
    args = parser.parse_args()
    config_path = (ROOT / args.config).resolve()
    config = load_config(config_path, args.model)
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
    from ..data import load_targeted, prepare_data
    from .training import run_targeted, training_steps

    device = args.device or ("cuda" if args.gpus or torch.cuda.is_available() else "cpu")
    parent = ROOT / config["parent_checkpoint"]
    if args.dry_run and args.prepare_only:
        parser.error("--dry-run 和 --prepare-only 互斥")
    if not args.prepare_only:
        if not parent.is_file():
            parser.error(f"找不到预训练检查点 {parent}")
        if device == "cuda" and (not torch.cuda.is_available()
                                 or (args.gpus and len(args.gpus) != torch.cuda.device_count())):
            parser.error("当前环境无法使用所选 CUDA 显卡，请检查编号和 PyTorch 环境")
        if device == "mps" and not torch.backends.mps.is_available():
            parser.error("当前环境没有可用的 MPS 设备")
    # 单个父进程完成编码后，再启动训练进程。数据准备耗时不会计入 DDP 等待时间。
    if not launched:
        directory = ROOT / config["data_dir"]
        print(f"准备并校验 SFT 数据 {directory}", flush=True)
        target_source = ROOT / config["target_source"]
        if not target_source.is_file():
            parser.error(f"找不到专项对话数据 {target_source}")
        tokenizer = ROOT / config["tokenizer"]
        manifest = prepare_data(ROOT / config["train_source"], None, tokenizer, directory, config["max_seq_len"])
        width = manifest["max_seq_len"]
        if parent.is_file():
            parent_state = torch.load(parent, weights_only=True, map_location="cpu", mmap=True)
            width = parent_state["model_config"]["max_seq_len"]
            del parent_state
        windows = load_targeted(target_source, tokenizer, width, directory.parent / "sft_targeted", verify=True)
        print(f"专项样本 {len(windows):,} | 总更新步数 {training_steps(config, len(windows)):,}", flush=True)
        del windows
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
            f"--nproc-per-node={len(args.gpus)}", "--module", "src.alignment.sft.cli",
            "--config", str(config_path), "--model", args.model, "--device", "cuda",
            *(["--dry-run"] if args.dry_run else []),
        ])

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
        run_targeted(config, target, rank, world_size, from_pretrain=True, dry_run=args.dry_run)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
