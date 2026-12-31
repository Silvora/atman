#!/usr/bin/env bash
# 准备、复核、前向检查在前台运行。只有明确选择学生规格才启动后台训练。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    printf '%s\n' 'bash scripts/distill.sh prepare [GPU编号|cpu]  本地教师生成并校验数据（默认 GPU 0）' \
        'bash scripts/distill.sh check                   离线回放教师轨迹并校验已有混合快照' \
        'bash scripts/distill.sh expand [GPU编号|cpu]   提取工具语料并用本地教师校验纠错和翻译' \
        'bash scripts/distill.sh mix                     复核轨迹，混合公开标注与 SFT 对话' \
        'bash scripts/distill.sh dry-run s|m|both [GPU编号列表|cpu|mps]  只检查，不更新权重' \
        'bash scripts/distill.sh s|m|both [GPU编号列表|cpu|mps]  后台训练（默认 0,1；both 先 S 后 M）'
    exit "$1"
}
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
action=${1:-help}
case "$action" in
    help|-h|--help) usage 0 ;;
    mix)
        (( $# == 1 )) || usage 2 >&2
        for file in catalog.parquet corrections.parquet xlam_zh.parquet; do
            if [[ ! -f data/processed/distill/$file ]]; then
                echo '缺少扩充数据，请先执行 bash scripts/distill.sh expand 0' >&2
                exit 1
            fi
        done
        exec python -u -m src.distillation.mixed ;;
    check) (( $# == 1 )) || usage 2 >&2; exec python -u -m src.distillation check ;;
    prepare|expand)
        (( $# <= 2 )) || usage 2 >&2
        if [[ ${2-0} == cpu ]]; then
            export CUDA_VISIBLE_DEVICES=''
        else
            [[ ${2-0} =~ ^(0|[1-9][0-9]*)$ ]] || usage 2 >&2
            export CUDA_VISIBLE_DEVICES=${2-0}
        fi
        if [[ $action == expand ]]; then
            python -u -m src.distillation.catalog
            python -u -m src.distillation.corrections
            exec python -u -m src.distillation.xlam
        fi
        exec python -u -m src.distillation "$@" ;;
    dry-run|--worker) shift ;;
    s|m|both) ;;
    *) usage 2 >&2 ;;
esac
(( $# == 1 || $# == 2 )) || usage 2 >&2
case "$1" in s|m|both) profile=$1 ;; *) usage 2 >&2 ;; esac
devices=${2-0,1}
command=(python -u -m src.distillation.train)
case "$devices" in
    cpu|mps) backend=$devices ;;
    *)
        [[ $devices =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || usage 2 >&2
        IFS=, read -r -a ids <<< "$devices"
        seen=,
        for id in "${ids[@]}"; do
            [[ $seen != *",$id,"* ]] || usage 2 >&2
            seen+="$id,"
        done
        export CUDA_VISIBLE_DEVICES="$devices"
        backend=cuda
        if (( ${#ids[@]} > 1 )); then
            command=(python -u -m torch.distributed.run --standalone --nproc-per-node="${#ids[@]}" --module src.distillation.train)
        fi ;;
esac
command+=(--model "$profile" --device "$backend")
case "$action" in
    dry-run) exec "${command[@]}" --dry-run ;;
    --worker) exec "${command[@]}" ;;
    *) exec python -m src.utils.background "outputs/logs/distill_${profile}.log" "${command[@]}" ;;
esac
