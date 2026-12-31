#!/usr/bin/env bash
# prepare 和 check 在前台运行。训练在后台运行，eval 使用同一份留出题复测。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    cat <<'EOF'
用法
  bash scripts/dpo.sh collect [s|m] [cpu|cuda]  可选，从已训练的 SFT 采集错答
  bash scripts/dpo.sh prepare                     准备共享偏好训练集与验证集
  bash scripts/dpo.sh check [s|m] [0,1]  前向检查，无权重更新
  bash scripts/dpo.sh [s|m|both] [0,1]   后台训练，both 依次训练 S 和 M
  bash scripts/dpo.sh eval [s|m] [0]     评测指定规格的 22 类任务
check 和 eval 省略模型规格时使用 M。
设备也可填写单个 GPU 编号、cpu 或 mps。
EOF
}

action=${1:-help}
case "$action" in
    help|-h|--help) usage; exit 0 ;;
    collect)
        if (( $# > 3 )); then usage >&2; exit 2; fi
        exec python -u -m src.alignment.dpo.pairs --model "${2:-m}" --device "${3:-cpu}" ;;
    prepare)
        shift
        prepare_module=src.alignment.dpo.shared
        case "${1:-}" in
            s|m) shift ;;
        esac
        # 显式传入自有 JSONL、词表、长度或验证比例时，沿用单来源准备流程。
        for arg in "$@"; do
            case "${arg%%=*}" in
                --input|--tokenizer|--max-seq-len|--validation-ratio) prepare_module=src.alignment.dpo.data; break ;;
            esac
        done
        exec python -u -m "$prepare_module" "$@"
        ;;
    s|m|both) model=$action; shift ;;
    check|eval|--worker)
        shift
        model=m
        case "${1:-}" in
            s|m) model=$1; shift ;;
            both)
                if [[ "$action" != --worker ]]; then usage >&2; exit 2; fi
                model=$1; shift ;;
        esac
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

config="configs/dpo.json"
if [[ "$action" == eval ]]; then
    checkpoint=$(python - "$config" "$model" <<'PY'
import sys
from pathlib import Path

from src.utils.training_config import load_config

config = load_config(Path(sys.argv[1]), sys.argv[2])
print(Path(config["output_dir"]) / "best.pt")
PY
)
    if [[ ! -s "$checkpoint" ]]; then echo "尚未生成 $checkpoint" >&2; exit 1; fi
    exec python -u -m src.benchmarks.model --checkpoint "$checkpoint" --device "$backend" \
        --suite data/eval/multitask_22_zh.jsonl --output "outputs/experiments/dpo_${model}.json"
fi

models=("$model")
if [[ "$model" == both ]]; then models=(s m); fi
python - "$config" "${models[@]}" <<'PY'
import sys
from pathlib import Path

from src.utils.training_config import load_config

for model in sys.argv[2:]:
    config = load_config(Path(sys.argv[1]), model)
    for field in ("parent_checkpoint", "tokenizer"):
        if not Path(config[field]).is_file():
            sys.exit(f"请检查 {field} 的配置路径 {config[field]}")
    for split in ("train", "validation"):
        path = Path(config["data_dir"]) / f"{split}.jsonl"
        if not path.is_file() or not path.stat().st_size:
            sys.exit(f"缺少 {path}，可执行 bash scripts/dpo.sh prepare 准备共享偏好数据。")
PY

if (( ranks > 1 )); then
    command=(python -u -m torch.distributed.run --standalone --nproc-per-node="$ranks" --module src.alignment.dpo.train)
else
    command=(python -u -m src.alignment.dpo.train)
fi
command+=(--config "$config" --device "$backend")
if [[ "$action" == check ]]; then exec "${command[@]}" --model "$model" --dry-run; fi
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
            printf '开始 DPO %s，设备 %s\n' "$size" "$devices"
            "${command[@]}" --model "$size" &
            child_pid=$!
            wait "$child_pid"
            child_pid=
        done
        printf 'DPO 队列已完成。\n'
        exit 0
    fi
    command=(bash scripts/dpo.sh --worker both "$devices")
else
    command+=(--model "$model")
    if [[ "$action" == --worker ]]; then exec "${command[@]}"; fi
fi

exec python -B -m src.utils.background "outputs/logs/dpo_${model}.log" \
    "${command[@]}"
