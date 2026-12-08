"""从本地公开训练表格和有状态标注的对话抽题，让专项 M 生成可验证的真实错答。"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from filelock import FileLock
import torch

from .coverage_lookup import pick
from .coverage_writing import request_revisions
from .data import ROOT, load_sft_tokenizer
from .multitask_data import excluded_prompts, normalized, user_keys
from .multitask_eval import encode_history, evaluate_batch
from ..model import AtmanLM, ModelConfig
from ..pretraining.data import sha256_file


RAW = ROOT / "data/raw"
CHECKPOINT = ROOT / "outputs/checkpoints/sft_multitask_m/best.pt"
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
OUTPUT = RAW / "dpo_m_verified_errors.jsonl"
# 与 scripts/download_data.sh 中固定版本的校验一致。
SOURCES = {
    "tableqa_train_tables.jsonl": "251b8240f8cf1ef5341a44023fabd33c289b4e33ce09690650508f730924de67",
    "risawoz_dst.zip": "c149447ec9f9bd12d4f0d7e979161f5a1140c51ae68223451c25c7cad1a0d2cb",
}


def pair_candidate(task, source, ref, group, history, question, answer):
    return {"task": task, "source": source, "source_ref": ref, "group": group,
            "messages": [*history, {"role": "user", "content": question}], "expected": answer}


def table_candidates(raw, tables):
    # 计算预算按原表分配。每份入选表格只取一行、两个不同标签且等长的多位非负整数。
    with (raw / "tableqa_train_tables.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    random.Random(72519).shuffle(records)
    selected = 0
    for table in records:
        header = table["header"]
        if len(set(header)) != len(header):
            continue
        ident = table["id"]
        rng = random.Random(pick(ident))
        candidates = []
        for i, row in enumerate(table["rows"]):
            cells = []
            for j, (label, value) in enumerate(zip(header, row)):
                if isinstance(value, (int, float)) and float(value).is_integer():
                    value = str(int(value))
                if (isinstance(value, str) and re.fullmatch(r"[0-9]{2,6}", value)
                        and 1 <= len(label.strip()) <= 18 and re.search(r"[\u3400-\u9fff]", label)):
                    cells.append((j, label, value))
            for a, b in combinations(cells, 2):
                if len(a[2]) == len(b[2]) and a[2] != b[2] and a[1] != b[1]:
                    candidates.append((i, a, b))
        if not candidates:
            continue
        i, a, b = rng.choice(candidates)
        if rng.randrange(2):
            a, b = b, a
        f, g = a[1], b[1]
        x, y = a[2], b[2]
        ref = f"{ident}|row={i}|cols={a[0]},{b[0]}"
        group = "tableqa:" + ident
        source = "tableqa_train_tables.jsonl"
        body = f"表格摘录：{f}为{x}，{g}为{y}。"
        history = []
        for label, value in ((f, x), (g, y)):
            question = f"{body}只写“{label}”的数值。"
            yield pair_candidate("字段提取", source, ref, group, [], question, value)
            if history:
                yield pair_candidate("多轮字段追问", source, ref, group, history,
                                     f"现在只写“{label}”的数值。", value)
            else:
                history = [{"role": "user", "content": question}, {"role": "assistant", "content": value}]
        # 数值列可作为数字，带前导零的编码保留字符串。
        if not x.startswith("0") and not y.startswith("0"):
            question = f"{body}以两个原字段名为键，数值用整数，只输出 JSON 对象。"
            yield pair_candidate("JSON结构化", source, ref, group, [], question, {f: int(x), g: int(y)})
        selected += 1
        if selected == tables:
            return


def revision_candidates(raw, count):
    rows = sorted(request_revisions(raw), key=lambda r: pick(r["source_ref"]))
    seen = set()
    for row in rows:
        ref = row["source_ref"]
        group = "risawoz:" + ref.split(":")[0]
        turns = row["messages"]
        if group in seen or len(turns[-1]["content"]) > 50:
            continue
        seen.add(group)
        yield pair_candidate("多轮修改", "risawoz_dst.zip", ref, group, turns[:-2],
                             turns[-2]["content"], turns[-1]["content"])
        if len(seen) == count:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tables", type=int, default=320, help="最多抽取多少张独立训练表")
    parser.add_argument("--dialogues", type=int, default=220, help="最多抽取多少段独立的真实改口对话")
    args = parser.parse_args()
    if min(args.tables, args.dialogues) < 1:
        parser.error("请指定正的原表、对话采样数")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for name, digest in SOURCES.items():
        if sha256_file(RAW / name) != digest:
            raise ValueError(f"公开训练源校验失败：{name}")
    fingerprint = sha256_file(args.checkpoint)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if (state["stage"] != "targeted_sft" or state["model_config"]["size"] != "m"
            or state["tokenizer_sha256"] != sha256_file(TOKENIZER)):
        raise ValueError("需要与当前词表一致的专项 M 权重")
    model = AtmanLM(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    model.eval().to(args.device)
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    blocked = excluded_prompts(ROOT)
    counts = Counter()
    cases = [*table_candidates(RAW, args.tables), *revision_candidates(RAW, args.dialogues)]
    # 合并同长度输入的推理批次；核验真实推理的自然结束，舍弃达到生成上限的草稿。
    prepared = []
    for case in cases:
        if any(key in blocked for key in user_keys(case["messages"])):
            counts["heldout_prompt"] += 1
            continue
        width = len(encode_history(case["messages"], tokenizer, ids))
        limit = 64 if case["task"] == "多轮修改" else 40
        if width + limit - 1 <= model.config.max_seq_len:
            prepared.append((limit, width, case))
    prepared.sort(key=lambda item: item[:2])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output) + ".lock"), TemporaryDirectory(dir=args.output.parent) as tmp:
        new_file = Path(tmp) / "pairs.jsonl"
        with new_file.open("w", encoding="utf-8") as out:
            for start in range(0, len(prepared), 8):
                batch = prepared[start : start + 8]
                limit = max(r[0] for r in batch)
                for result in evaluate_batch([r[2] for r in batch], model, tokenizer, ids, limit, args.device):
                    rejected = result["answer"].strip()
                    if not result["stopped"] or not rejected or "�" in rejected or "<|" in rejected:
                        counts["unfinished_or_invalid"] += 1
                        continue
                    expected = result["expected"]
                    chosen = expected if isinstance(expected, str) else json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
                    # 标点或额外解释中的唯一数值已答对时，不用作“抄错字段”的负例。
                    numbers = re.findall(r"[0-9]+", rejected)
                    same_value = chosen.isascii() and chosen.isdigit() and set(numbers) == {chosen}
                    same_revision = result["task"] == "多轮修改" and normalized(chosen) == normalized(rejected)
                    if result["correct"] or same_value or same_revision:
                        counts["correct_or_equivalent"] += 1
                        continue
                    item = {k: result[k] for k in ("source", "source_ref", "group", "task", "messages")}
                    item.update(chosen=chosen, rejected=rejected, source_sha256=SOURCES[item["source"]],
                                checkpoint_sha256=fingerprint, checkpoint_step=state["step"],
                                decoding="greedy-fp32", stop_reason=result["stop_reason"])
                    out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    counts[item["task"]] += 1
                if (start + 8) % 80 == 0:
                    print(f"已生成 {start + 8}/{len(prepared)}，{dict(counts)}", flush=True)
        if not new_file.stat().st_size:
            raise ValueError("没有通过核验的真实错答")
        new_file.replace(args.output)
    print(json.dumps({"candidates": len(cases), "counts": counts, "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
