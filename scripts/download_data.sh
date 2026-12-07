#!/usr/bin/env bash
# 无参数下载 TinyBrain 的预训练及配套文件；--sft 只下载多任务 SFT 所需原始文件。
set -euo pipefail

fail() {
    printf '错误：%s\n' "$*" >&2
    exit 1
}

usage() {
    printf '%s\n' 'bash scripts/download_data.sh          下载 TinyBrain 预训练及配套数据' \
                   'bash scripts/download_data.sh --sft    下载并校验多任务 SFT 的 6 个公开来源'
}

case "$#:${1:-}" in
    0:) profile=pretrain ;;
    1:--sft) profile=sft ;;
    1:--help|1:-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
TINYBRAIN=https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset/resolve/19e078f12b094ea3d38ceabbdff33fb7e9d4e537
RAW=data/raw
LOCK_FILE=

# 每行是项目内目标路径、字节数、SHA-256、固定版本 URL；末列可写同一份文件的备用地址。
FILES=(
    "$RAW/sft_small.parquet|344072663|704cca88937bd2326897bf6d5df8542def1fe41ad518ce128b377ede5e9a71d8|$TINYBRAIN/posttrain/sft_small.parquet"
    "$RAW/sft_heldout.parquet|3077275|a67c6424ea9c43fc466d4d249b270e1f3b9a98144aa882cb1769b8bcf4eef1f0|$TINYBRAIN/posttrain/sft_heldout.parquet"
    "$RAW/eval_tasks.parquet|478000|d78b9105a59428b4d3b97df78ea2f4ce4ea10eafbdb7a02a03a6c708637b07b8|$TINYBRAIN/posttrain/eval_tasks.parquet"
)
if [[ $profile == pretrain ]]; then
    FILES=("$RAW/pretrain_mini.parquet|10303014056|146dfc88175351516e82c5d3205a3f0928ce6cc9758bb12a30ddff45897e7949|$TINYBRAIN/pretrain_mini.parquet" "${FILES[@]}")
else
    MS=https://www.modelscope.cn/datasets
    HF=https://huggingface.co/datasets
    GH=https://raw.githubusercontent.com
    CDN=https://cdn.jsdelivr.net/gh
    XDAILY=6e7ecf54c9f169215b4b8c18995c7aac74117127
    CROSSWOZ=df82c9fdff91b9b130f2d6b89110d3870ba6260e
    FILES+=(
        "$RAW/sft_t2t.jsonl|14096018369|b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79|$MS/gongjy/minimind_dataset/resolve/74aad49fa4443e7ed640d44bc4e9c7d1fe71ada5/sft_t2t.jsonl|$HF/jingyaogong/minimind_dataset/resolve/312afb4f76391145c6902f765bb51691c09a12f5/sft_t2t.jsonl"
        "$RAW/belle_train_2m_cn.jsonl|1938178724|71f0807082eb991d3ebab0cb67fe06df59841ba7501a452fe4bca051f0967a8b|$MS/AI-ModelScope/train_2M_CN/resolve/8385f175ef3bb809f545ef8de9c1a6ba5f65f983/train_2M_CN.jsonl"
        "$RAW/firefly-train-1.1M.jsonl|1171119212|31866264531f849b3eddd5a8bc51e6e611226425654188ac05c94fd283a658c7|$MS/AI-ModelScope/firefly-train-1.1M/resolve/66e311d6f09ec795b3389ebb439e6536bf73acc6/firefly-train-1.1M.jsonl|$HF/YeungNLP/firefly-train-1.1M/resolve/92947564f0b6bac44c405272df8cd7247937fc2d/firefly-train-1.1M.jsonl"
        "$RAW/xdailydialog_zh_train.txt|5213086|cb34993c5c3eb7a8c6d3e620fba7f54a1677e4151860497e726ac5d4a96b7bf2|$CDN/liuzeming01/XDailyDialog@$XDAILY/data/zh_train_human.txt|$GH/liuzeming01/XDailyDialog/$XDAILY/data/zh_train_human.txt"
        "$RAW/crosswoz_train.zip|13624132|b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8|$CDN/thu-coai/CrossWOZ@$CROSSWOZ/data/crosswoz/train.json.zip|$GH/thu-coai/CrossWOZ/$CROSSWOZ/data/crosswoz/train.json.zip"
    )
fi

TOTAL_BYTES=0
for entry in "${FILES[@]}"; do
    IFS='|' read -r relative_path expected_bytes _ <<< "$entry"
    TOTAL_BYTES=$((TOTAL_BYTES + expected_bytes))
    printf '  %s  (%s 字节)\n' "$relative_path" "$expected_bytes"
done
awk -v bytes="$TOTAL_BYTES" 'BEGIN { printf "清单大小：%.3f GB（已有完整文件将校验后复用）\n", bytes / 1000000000 }'

command -v curl >/dev/null 2>&1 || fail '未找到 curl，请先安装。'
if command -v sha256sum >/dev/null 2>&1; then
    HASH_COMMAND=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    HASH_COMMAND=(shasum -a 256)
else
    fail '未找到 sha256sum 或 shasum，请先安装其中一个。'
fi

cleanup_lock() {
    if [[ -n "$LOCK_FILE" ]]; then
        rm -f -- "$LOCK_FILE"
        LOCK_FILE=
    fi
}
trap cleanup_lock EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

file_bytes() {
    wc -c < "$1" | tr -d '[:space:]'
}

verify_file() {
    local path="$1" expected_size="$2" expected_hash="$3" actual_size actual_hash
    actual_size="$(file_bytes "$path")"
    if [[ "$actual_size" != "$expected_size" ]]; then
        printf '大小不符：%s（应为 %s，实际 %s 字节）\n' "$path" "$expected_size" "$actual_size" >&2
        return 1
    fi
    # 从标准输入计算摘要，避免路径中的空格、反斜杠影响摘要输出解析。
    actual_hash="$("${HASH_COMMAND[@]}" < "$path")"
    actual_hash="${actual_hash%% *}"
    if [[ "$actual_hash" != "$expected_hash" ]]; then
        printf 'SHA-256 不符：%s\n预期：%s\n实际：%s\n' "$path" "$expected_hash" "$actual_hash" >&2
        return 1
    fi
}

download_file() {
    local relative_path="$1" expected_size="$2" expected_hash="$3"
    local url="$4" mirror="$5" endpoint
    local curl_flags=(--fail --location --show-error --progress-bar
        --proto '=https' --proto-redir '=https' --connect-timeout 20
        --speed-limit 1 --speed-time 120 --retry 3 --retry-delay 2)
    local target="$PROJECT_ROOT/$relative_path" partial lock_path partial_size status
    partial="$target.part"
    lock_path="$target.lock"
    mkdir -p -- "$(dirname -- "$target")"
    if ! (set -C; printf '%s\n' "$$" > "$lock_path") 2>/dev/null; then
        fail "无法取得文件锁：${lock_path}。检查是否有另一下载进程；若进程已结束，再清理残留锁。"
    fi
    LOCK_FILE="$lock_path"

    [[ ! -L "$target" && ! -L "$partial" ]] || fail "下载目标不能是符号链接：$target 或 $partial"
    if [[ -e "$target" ]]; then
        [[ -f "$target" ]] || fail "目标已存在且不是普通文件：$target"
        printf '检查已有文件：%s\n' "$target"
        if verify_file "$target" "$expected_size" "$expected_hash"; then
            printf '校验通过，跳过下载。\n'
            cleanup_lock
            return 0
        fi
        fail "已有文件不完整或已改变，未覆盖。请将其移走或重命名后重试：$target"
    fi

    partial_size=0
    if [[ -e "$partial" ]]; then
        [[ -f "$partial" ]] || fail "临时路径不是普通文件：$partial"
        partial_size="$(file_bytes "$partial")"
        [[ "$partial_size" -le "$expected_size" ]] || fail "临时文件超出预期大小；请移走或重命名后重试：$partial"
    fi
    # 已传完但尚未改名的临时文件直接校验，不再次请求 Range，避免 HTTP 416。
    if [[ "$partial_size" -lt "$expected_size" ]]; then
        printf '下载：%s（从 %s 字节开始）\n' "$relative_path" "$partial_size"
        for endpoint in "$url" "$mirror"; do
            [[ -n "$endpoint" ]] || continue
            if curl "${curl_flags[@]}" --continue-at - --output "$partial" "$endpoint"; then
                status=0
                break
            else
                status=$?
            fi
            # 部分 CDN 不支持 Range；清除续传选项后由 curl 从头写入临时文件。
            if [[ $status == 33 ]]; then
                printf '该地址不支持续传，重新获取此文件。\n'
                if curl "${curl_flags[@]}" --output "$partial" "$endpoint"; then
                    status=0
                    break
                else
                    status=$?
                fi
            fi
        done
        if [[ $status -ne 0 ]]; then
            printf '下载失败（curl %s）。临时文件已保留，重跑同一命令续传：%s\n' "$status" "$partial" >&2
            return "$status"
        fi
    fi
    printf '校验大小与 SHA-256：%s\n' "$relative_path"
    if ! verify_file "$partial" "$expected_size" "$expected_hash"; then
        fail "临时文件未通过校验，未标记为完成。请移走或重命名后重新下载：$partial"
    fi
    mv -- "$partial" "$target"
    printf '完成：%s\n' "$target"
    cleanup_lock
}

for entry in "${FILES[@]}"; do
    IFS='|' read -r relative_path expected_bytes expected_sha url mirror <<< "$entry"
    download_file "$relative_path" "$expected_bytes" "$expected_sha" "$url" "$mirror"
done
printf '全部 %s 个文件已通过大小与 SHA-256 校验。\n' "${#FILES[@]}"
