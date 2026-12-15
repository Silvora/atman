#!/usr/bin/env bash
# 前台运行，支持交互输入、单条提示和 JSON 输出。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python -B -m src.agents.runtime "$@"
