"""分词命令行实现，后台运行入口为 bash scripts/train_tokenizer.sh。"""

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="基础清洗、训练 8192 词表并编码预训练数据")
    parser.add_argument("--config", default="configs/tokenizer.json", help="配置文件；相对路径以项目根目录为准")
    args = parser.parse_args()
    try:
        from .tokenization import run
        run(PROJECT_ROOT / args.config, PROJECT_ROOT)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"分词失败：{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "分词已中断。重新运行命令将按配置重新构建。\n")


if __name__ == "__main__":
    main()
