"""预训练命令行入口，支持单卡以及单机多卡 DDP。"""
import argparse
import os
from pathlib import Path
import sys

from ..utils.training_config import PRETRAIN_CONFIG

ROOT = Path(__file__).resolve().parents[2]


def gpu_ids(value):
    """按 CUDA_VISIBLE_DEVICES 的顺序解释显卡编号。"""
    parts = [item.strip() for item in value.split(",")]
    if not all(item.isascii() and item.isdecimal() for item in parts):
        raise argparse.ArgumentTypeError("GPU 编号应为非负整数，例如 1 或 0,1")
    ids = [str(int(item)) for item in parts]
    if len(ids) != len(set(ids)):
        raise argparse.ArgumentTypeError("GPU 编号不能重复")
    return ids


def select_gpus(args):
    if "LOCAL_RANK" in os.environ or "RANK" in os.environ:
        raise ValueError("使用外部 torchrun 启动时，请通过 CUDA_VISIBLE_DEVICES 选卡并省略 --gpus")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not set(args.gpus).issubset(item.strip() for item in visible.split(",")):
        raise ValueError(f"所选 GPU 超出 CUDA_VISIBLE_DEVICES={visible!r}；请检查当前环境的 GPU 编号")

    # 必须在导入训练模块和 CUDA 初始化之前设置，两个入口读取同一份训练配置。
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpus)
    os.environ["ATMAN_REQUIRE_CUDA"] = "1"
    import torch

    if torch.cuda.device_count() != len(args.gpus) or not torch.cuda.is_available():
        raise RuntimeError(f"无法使用选定 GPU {','.join(args.gpus)}；请检查 GPU 编号、驱动和 PyTorch 构建")
    if len(args.gpus) > 1:
        # exec 让后台 PID 直接成为 torchrun 进程，子进程从 LOCAL_RANK 读取设备。
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc-per-node={len(args.gpus)}", "--module", "src.pretraining.pretrain",
                   "--config", str(args.config), "--model", args.model]
        if args.steps is not None:
            command.extend(["--steps", str(args.steps)])
        os.execvpe(sys.executable, command, os.environ)


def main():
    parser = argparse.ArgumentParser(description="Atman 预训练（在 conda atman 环境运行）")
    parser.add_argument("--config", type=Path, default=ROOT / PRETRAIN_CONFIG)
    parser.add_argument("--model", choices=("s", "m"), default="s", help="选择预训练的模型规格")
    parser.add_argument("--gpus", type=gpu_ids, metavar="ID[,ID...]",
                        help="CUDA 显卡编号，例如 --gpus 1 单卡、--gpus 0,1 双卡；默认由配置选择设备")
    parser.add_argument("--steps", type=int, help="本次从第 0 步开始最多训练多少次更新，使用配置的学习率计划")
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps 必须是正整数")
    try:
        if args.gpus is not None:
            select_gpus(args)
        from .training import train

        train(args.config, model_size=args.model, steps_this_run=args.steps)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        parser.exit(1, f"错误：{exc}\n")


if __name__ == "__main__":
    main()
