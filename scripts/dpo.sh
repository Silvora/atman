#!/usr/bin/env bash
# prepare 和 check 在前台运行。s/m 在后台训练，eval 使用同一份留出题复测。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    cat <<'EOF'
用法
  bash scripts/dpo.sh prepare            下载并准备 S/M 共用的扩充偏好数据
  bash scripts/dpo.sh check [s|m] [0,1]  前向检查，无权重更新
  bash scripts/dpo.sh s|m [0,1]          后台训练，从配置的父权重开始，本阶段从第 0 步计数
  bash scripts/dpo.sh eval [s|m] [0]     评测指定规格的 22 类任务
check 和 eval 省略模型规格时使用 M。
设备也可填写单个 GPU 编号、cpu 或 mps。
EOF
}

action=${1:-help}
case "$action" in
    help|-h|--help) usage; exit 0 ;;
    prepare)
        shift
        prepare_module=src.alignment.prepare_dpo_expanded
        # 显式传入自有 JSONL、词表、长度或验证比例时，沿用单来源准备流程。
        for arg in "$@"; do
            case "${arg%%=*}" in
                --input|--tokenizer|--max-seq-len|--validation-ratio) prepare_module=src.alignment.prepare_dpo; break ;;
            esac
        done
        exec python -u -m "$prepare_module" "$@"
        ;;
    s|m) model=$action; shift ;;
    check|eval)
        shift
        model=m
        case "${1:-}" in s|m) model=$1; shift ;; esac
        ;;
    *) usage >&2; exit 2 ;;
esac
devices=${1:-0,1}
if [[ "$action" == eval ]]; then devices=${1:-0}; fi
if (( $# > 1 )); then usage >&2; exit 2; fi

case "$devices" in
    cpu|mps) backend=$devices; ranks=1 ;;
    *)
        if [[ ! "$devices" =~ ^[0-9]+(,[0-9]+)*$ ]]; then usage >&2; exit 2; fi
        IFS=, read -r -a gpu_ids <<< "$devices"
        ranks=${#gpu_ids[@]}
        if [[ "$action" == eval && "$ranks" -ne 1 ]]; then
            echo '评测使用单卡，请选择一个 GPU 编号。' >&2; exit 2
        fi
        export CUDA_VISIBLE_DEVICES="$devices"
        backend=cuda ;;
esac

config="configs/dpo_${model}.json"
if [[ "$action" == eval ]]; then
    checkpoint=$(python -c 'import json, sys; from pathlib import Path; print(Path(json.load(open(sys.argv[1]))["output_dir"]) / "best.pt")' "$config")
    if [[ ! -s "$checkpoint" ]]; then echo "尚未生成 $checkpoint" >&2; exit 1; fi
    exec python -u -m src.alignment.multitask_eval --checkpoint "$checkpoint" --device "$backend" \
        --suite data/eval/multitask_22_zh.jsonl --output "outputs/experiments/dpo_${model}/after_dpo.json"
fi

python - "$config" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
for field in ("parent_checkpoint", "tokenizer"):
    if not Path(config[field]).is_file():
        sys.exit(f"请检查 {field} 的配置路径 {config[field]}")
for split in ("train", "validation"):
    path = Path(config["data_dir"]) / f"{split}.jsonl"
    if not path.is_file() or not path.stat().st_size:
        sys.exit(f"缺少 {path}，可执行 bash scripts/dpo.sh prepare 准备偏好数据。")
PY

if (( ranks > 1 )); then
    command=(python -u -m torch.distributed.run --standalone --nproc-per-node="$ranks" --module src.alignment.dpo_train)
else
    command=(python -u -m src.alignment.dpo_train)
fi
command+=(--config "$config" --device "$backend")
if [[ "$action" == check ]]; then exec "${command[@]}" --dry-run; fi

# PID 对应 Python 或 torchrun。torchrun 会把 TERM 转发给所有本地训练进程。
mkdir -p outputs/logs
log="$PWD/outputs/logs/dpo_${model}_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup "${command[@]}" </dev/null >"$log" 2>&1 &
printf '后台 PID：%s\n查看进度：tail -f %q\n' "$!" "$log"
