#!/usr/bin/env bash
# 使用当前 conda 环境，在后台训练词表并编码语料。
set -euo pipefail

usage() {
    printf '%s\n' '用法：bash scripts/train_tokenizer.sh [--config 配置文件]' \
        '每次按 configs/tokenizer.json 或指定配置重新构建词表和编码，日志写入 outputs/logs/。'
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac
config=configs/tokenizer.json
if (( $# > 0 )); then
    if [[ $# != 2 || $1 != --config ]]; then
        usage >&2
        exit 2
    fi
    config=$2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f "$config" ]] || { printf '找不到配置文件：%s\n' "$config" >&2; exit 1; }
exec python -B -m src.utils.background "outputs/logs/tokenizer.log" \
    python -u -m src.pretraining.train_tokenizer --config "$config"
