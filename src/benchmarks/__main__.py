"""加载统一评测配置。每个进程只加载一种规格的权重。"""

import argparse
import json
from pathlib import Path

from ..harness.inference import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("agent", "model", "distill", "system", "int8"))
    parser.add_argument("size", choices=("s", "m"))
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.json")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if args.task in ("distill", "system", "int8"):
            from .suite import run_suite
            run_suite(args.task, args.size, args.device, config)
            return
        if args.task == "agent":
            from .agent import run
        else:
            from .model import run
        settings = config[args.task].copy()
        checkpoint = ROOT / config["checkpoints"][args.size]
        suite = ROOT / settings.pop("suite")
        output = ROOT / config["output_dir"] / f"{args.task}_{args.size}.json"
        run(size=args.size, checkpoint=checkpoint, suite=suite, output=output, device=args.device, **settings)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
