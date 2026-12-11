#!/usr/bin/env bash
# 准备数据与前向检查在前台运行。训练在后台从同规格的 DPO 开始。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    printf '%s\n' 'bash scripts/rl.sh prepare' \
        'bash scripts/rl.sh check [s|m] [GPU编号列表|cpu|mps]' \
        'bash scripts/rl.sh [s|m|both] [GPU编号列表|cpu|mps]' \
        'both 依次训练 S 和 M。'
}

action=${1:-help}
case "$action" in
    help|-h|--help) usage; exit 0 ;;
    prepare)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        bash scripts/download_data.sh --rl
        exec python -u -m src.reasoning.data ;;
    check|--worker)
        shift
        model=${1:-m}
        if (( $# )); then shift; fi ;;
    s|m|both) model=$action; shift ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi
case "$model" in
    s|m) models=("$model") ;;
    both)
        if [[ "$action" == check ]]; then usage >&2; exit 2; fi
        models=(s m) ;;
    *) usage >&2; exit 2 ;;
esac

devices=${1:-0,1}
case "$devices" in
    cpu|mps) backend=$devices; ranks=1 ;;
    *)
        if [[ ! "$devices" =~ ^[0-9]+(,[0-9]+)*$ ]]; then usage >&2; exit 2; fi
        IFS=, read -r -a ids <<< "$devices"
        ranks=${#ids[@]}
        export CUDA_VISIBLE_DEVICES="$devices"
        backend=cuda ;;
esac

config=configs/rl.json
python - "$config" "${models[@]}" <<'PY'
from pathlib import Path
import sys

from src.training_config import load_config

for model in sys.argv[2:]:
    config = load_config(Path(sys.argv[1]), model)
    if not Path(config["parent_checkpoint"]).is_file():
        sys.exit(f'找不到 DPO 父权重 {config["parent_checkpoint"]}')
    if not (Path(config["data_dir"]) / "manifest.json").is_file():
        sys.exit("请运行 bash scripts/rl.sh prepare 准备 RL 数据")
PY

if (( ranks > 1 )); then
    command=(python -u -m torch.distributed.run --standalone --nproc-per-node="$ranks" --module src.reasoning.train)
else
    command=(python -u -m src.reasoning.train)
fi
command+=(--config "$config" --device "$backend")
if [[ "$action" == check ]]; then exec "${command[@]}" --model "$model" --dry-run; fi

ATMAN_RUN_TIMESTAMP=$(python -m src.run_directory)
export ATMAN_RUN_TIMESTAMP
if [[ "$model" == both ]]; then
    if [[ "$action" == --worker ]]; then
        child_pid=
        stop_queue() {
            if [[ -n $child_pid ]]; then
                kill -TERM "$child_pid" 2>/dev/null || true
                wait "$child_pid" || true
            fi
            exit 143
        }
        trap stop_queue TERM
        for size in "${models[@]}"; do
            printf '开始 RL %s，设备 %s\n' "$size" "$devices"
            "${command[@]}" --model "$size" &
            child_pid=$!
            wait "$child_pid"
            child_pid=
        done
        printf 'RL 队列已完成。\n'
        exit 0
    fi
    command=(bash scripts/rl.sh --worker both "$devices")
else
    command+=(--model "$model")
    if [[ "$action" == --worker ]]; then exec "${command[@]}"; fi
fi

mkdir -p outputs/logs
log="$PWD/outputs/logs/rl_${model}_${ATMAN_RUN_TIMESTAMP}.log"
set -o noclobber
: >"$log"
nohup "${command[@]}" </dev/null >>"$log" 2>&1 &
printf '后台 PID：%s\n查看进度：tail -f %q\n' "$!" "$log"
