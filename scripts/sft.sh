#!/usr/bin/env bash
# 在当前 Python 环境中复用预训练词表，准备对话并启动指令微调。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    printf '%s\n' '用法：bash scripts/sft.sh [s|m|both|multitask-s|multitask-m] [GPU编号列表|cpu|mps]' \
        '默认：s 0,1。both 在同一组卡上先训练 S 再训练 M。' \
        '每次按配置从第 0 步开始。专项训练读取对应规格的通用 SFT 检查点。' \
        '只准备数据：bash scripts/sft.sh prepare'
}

worker=false
if [[ ${1:-} == --worker ]]; then
    worker=true
    shift
fi
case "${1:-s}" in
    -h|--help) usage; exit 0 ;;
    prepare)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        exec python -u -m src.alignment.sft --config configs/sft_s.json --prepare-only ;;
    both) models=(s m) ;;
    multitask-s|multitask-m) models=("multitask_${1#multitask-}") ;;
    s|m) models=("${1:-s}") ;;
    *) usage >&2; exit 2 ;;
esac
profile=${1:-s}
devices=${2:-0,1}
if (( $# > 2 )); then usage >&2; exit 2; fi
case "$devices" in
    cpu|mps) device_args=(--device "$devices") ;;
    *)
        if [[ ! $devices =~ ^[0-9]+(,[0-9]+)*$ ]]; then usage >&2; exit 2; fi
        device_args=(--gpus "$devices") ;;
esac

if [[ $worker == false ]]; then
    mkdir -p outputs/logs
    log="$PWD/outputs/logs/sft_${profile}_$(date +%Y%m%d_%H%M%S)_$$.log"
    nohup bash scripts/sft.sh --worker "$profile" "$devices" </dev/null >"$log" 2>&1 &
    printf '后台 PID：%s\n查看进度：tail -f %q\n' "$!" "$log"
    exit 0
fi

# kill 启动时打印的 PID 会同时停止当前 Python/torchrun 和后续队列。
child_pid=
stop_queue() {
    if [[ -n $child_pid ]]; then
        kill -TERM "$child_pid" 2>/dev/null || true
        wait "$child_pid" || true
    fi
    exit 143
}
trap stop_queue TERM
for model in "${models[@]}"; do
    config="configs/sft_$model.json"
    printf '模型 %s，设备 %s，配置 %s\n' "$model" "$devices" "$config"
    python -u -m src.alignment.sft --config "$config" "${device_args[@]}" &
    child_pid=$!
    wait "$child_pid"
    child_pid=
done
printf 'SFT 队列已完成。\n'
