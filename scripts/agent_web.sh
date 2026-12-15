#!/usr/bin/env bash
# 本地网页和 Agent API 共用一个端口。普通模式仍可独立使用 serve .
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python -B -m src.agents.server "$@"
