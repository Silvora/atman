#!/usr/bin/env bash
# 默认后台用 GPU 0、1 依次完成 S 和 M。训练参数读取各自的 JSON 配置。
set -euo pipefail

usage() {
    printf '%s\n' '用法：bash scripts/pretrain.sh [both|s|m] [GPU编号列表]' \
        '每次从第 0 步开始，轮数取自所选模型的预训练配置。' \
        '默认：both 0,1；例如：bash scripts/pretrain.sh s 1'
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi

worker=false
if [[ ${1:-} == --worker ]]; then
    worker=true
    shift
fi
profile=${1:-both}
gpus=${2:-0,1}
if (( $# > 2 )) || [[ ! $gpus =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    usage >&2
    exit 2
fi
case "$profile" in
    both) models=(s m) ;;
    s|m) models=("$profile") ;;
    *) usage >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $worker == false ]]; then
    mkdir -p outputs/logs
    log="$PWD/outputs/logs/pretrain_${profile}_$(date +%Y%m%d_%H%M%S)_$$.log"
    nohup bash scripts/pretrain.sh --worker "$profile" "$gpus" </dev/null >"$log" 2>&1 &
    printf '后台 PID：%s\n查看进度：tail -f %q\n' "$!" "$log"
    exit 0
fi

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
    config="configs/pretrain_$model.json"
    printf '模型 %s，GPU %s，配置 %s\n' "$model" "$gpus" "$config"
    python -u -m src.pretraining.pretrain --config "$config" --gpus "$gpus" &
    child_pid=$!
    if wait "$child_pid"; then
        child_pid=
    else
        status=$?
        printf '模型 %s 退出，状态码 %s，队列已停止。\n' "$model" "$status" >&2
        exit "$status"
    fi
done
printf '训练队列已完成。\n'
