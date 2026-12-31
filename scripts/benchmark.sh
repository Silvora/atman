#!/usr/bin/env bash
# 前台只读评测。双卡时每张卡独立加载一个模型，无需 torchrun。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    printf '%s\n' '用法：bash scripts/benchmark.sh agent|model|distill|system|int8 s|m|both [0|0,1|cpu|mps]' \
        'agent/model：RL 基线；distill：蒸馏综合复测；system：系统验收；int8：CPU 量化对比。' \
        '省略设备时自动选择。both 在单设备上依次评测，指定两张卡时分别评测 S 和 M。'
    exit "$1"
}
case "${1:-help}" in help|-h|--help) usage 0 ;; agent|model|distill|system|int8) task=$1 ;; *) usage 2 >&2 ;; esac
(( $# >= 2 && $# <= 3 )) || usage 2 >&2
case "$2" in s|m) models=("$2") ;; both) models=(s m) ;; *) usage 2 >&2 ;; esac
devices=${3-auto}
if [[ $task == int8 ]]; then
    [[ $devices == cpu || $devices == auto ]] || usage 2 >&2
    devices=cpu
fi
command=(python -B -u -m src.benchmarks "$task")
case "$devices" in
    auto) ;;
    cpu|mps) command+=(--device "$devices") ;;
    *)
        [[ "$devices" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))?$ ]] || usage 2 >&2
        IFS=, read -r -a ids <<< "$devices"
        if (( ${#ids[@]} == 2 )); then
            [[ "$2" == both && "${ids[0]}" != "${ids[1]}" ]] || usage 2 >&2
            pids=()
            trap 'kill "${pids[@]}" 2>/dev/null || true; exit 130' INT TERM
            for i in 0 1; do
                CUDA_VISIBLE_DEVICES="${ids[i]}" "${command[@]}" "${models[i]}" --device cuda &
                pids+=("$!")
            done
            status=0
            for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
            exit "$status"
        fi
        export CUDA_VISIBLE_DEVICES="$devices"
        command+=(--device cuda) ;;
esac
for size in "${models[@]}"; do
    "${command[@]}" "$size"
done
