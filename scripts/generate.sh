#!/usr/bin/env bash
# 前台加载基座模型，支持单条提示词和交互续写。
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python -B -m src.pretraining.generate "$@"
