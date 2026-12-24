"""保留原有的 Python 和命令行入口。"""

from .agent import Agent, build_registry, features
from ..api.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
