#!/usr/bin/env bash
# 从训练好的 best.pt 导出供静态页面加载的模型与词表。
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python -B -m src.web.export_onnx "$@"
