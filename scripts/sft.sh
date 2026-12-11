#!/usr/bin/env bash
# 在当前 Python 环境中复用预训练词表，准备对话并启动指令微调。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    printf '%s\n' '用法：bash scripts/sft.sh [s|m|both] [GPU编号列表|cpu|mps]' \
        '每个规格从对应预训练基座开始，在同一次 SFT 中使用通用与专项数据。' \
        'both 依次训练 S 和 M。默认使用 s 0,1。' \
        '只准备数据：bash scripts/sft.sh prepare [s|m]'
}

child_pid=
run_child() {
    "$@" &
    child_pid=$!
    wait "$child_pid"
    child_pid=
}

prepare_general() {
    run_child python -u -m src.alignment.prepare
}

prepare_specialty() {
    prepare_general
    run_child python -u -m src.alignment.sft.comparison
    run_child python -u -m src.alignment.sft.prepare_data
}

# 终止脚本时，向当前准备或训练进程转发信号。
stop_queue() {
    if [[ -n $child_pid ]]; then
        kill -TERM "$child_pid" 2>/dev/null || true
        wait "$child_pid" || true
    fi
    exit 143
}
trap stop_queue TERM

worker=false
if [[ ${1:-} == --worker ]]; then
    worker=true
    shift
fi
profile=${1:-s}
config="configs/sft.json"
case "$profile" in
    -h|--help) usage; exit 0 ;;
    prepare)
        if (( $# > 2 )); then usage >&2; exit 2; fi
        case "${2:-s}" in
            s|m)
                prepare_specialty
                exec python -u -m src.alignment.sft.cli --config "$config" --model "${2:-s}" --prepare-only ;;
            *) usage >&2; exit 2 ;;
        esac ;;
    both) models=(s m) ;;
    s|m) models=("$profile") ;;
    *) usage >&2; exit 2 ;;
esac
devices=${2:-0,1}
if (( $# > 2 )); then usage >&2; exit 2; fi
case "$devices" in
    cpu|mps) device_args=(--device "$devices") ;;
    *)
        if [[ ! $devices =~ ^[0-9]+(,[0-9]+)*$ ]]; then usage >&2; exit 2; fi
        device_args=(--gpus "$devices") ;;
esac

ATMAN_RUN_TIMESTAMP=$(python -m src.run_directory)
export ATMAN_RUN_TIMESTAMP
if [[ $worker == false ]]; then
    mkdir -p outputs/logs
    log="$PWD/outputs/logs/sft_${profile//-/_}_${ATMAN_RUN_TIMESTAMP}.log"
    set -o noclobber
    : >"$log"
    nohup bash scripts/sft.sh --worker "$profile" "$devices" </dev/null >>"$log" 2>&1 &
    printf '后台 PID：%s\n查看进度：tail -f %q\n' "$!" "$log"
    exit 0
fi

prepare_specialty
for model in "${models[@]}"; do
    printf '模型 %s，设备 %s，配置 %s\n' "$model" "$devices" "$config"
    run_child python -u -m src.alignment.sft.cli --config "$config" --model "$model" "${device_args[@]}"
done
printf 'SFT 队列已完成。\n'
