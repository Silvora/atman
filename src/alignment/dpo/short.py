"""为 M 构建短答 DPO 数据，补充源自公开标注的真实多轮错答。"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import chain, islice
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock

from ..data import ROOT, load_sft_tokenizer
from .pairs import SOURCE_DIGESTS, annotated_rows
from ..sft.multitask import user_keys
from .data import SPLITS, prompt_hash
from .expanded import error_rows, intact_pairs, json_rows
from ...pretraining.data import sha256_file
from ...utils.training_config import DPO_CONFIG, load_config


MAX_CHOSEN = 128
MAX_LONGER = 32
VALIDATION_THRESHOLD = 2**64 * 2 // 100


def selected_rows(records, tokenizer):
    """按实际训练词表计算答案长度，保留完整回答与原始排序。"""
    encode = getattr(tokenizer, "encode_batch_fast", tokenizer.encode_batch)
    while batch := list(islice(records, 1024)):
        texts = list(dict.fromkeys(row[key] for row in batch for key in ("chosen", "rejected")))
        lengths = dict(zip(texts, (len(e.ids) for e in encode(texts, add_special_tokens=False)), strict=True))
        for row in batch:
            chosen = lengths[row["chosen"]]
            yield row, chosen <= MAX_CHOSEN and chosen - lengths[row["rejected"]] <= MAX_LONGER


def collect(base, supplement, raw, tokenizer, blocked, settings, destination):
    rejected = Counter()
    supplemental_counts = defaultdict(Counter)
    supplements = chain(error_rows(supplement), annotated_rows(raw, blocked))
    extra = [
        {**original, **row, "source": source, "source_ref": ref}
        for source, ref, original, row in intact_pairs(
            supplements, tokenizer, blocked, supplemental_counts
        )
    ]
    # 只有补充样本需要与父数据做跨来源判重，其余样本已由原构建器去重。
    eligible_extra = [row for row, eligible in selected_rows(iter(extra), tokenizer) if eligible]
    extra_histories = {prompt_hash(row["messages"]) for row in eligible_extra}
    known_pairs = defaultdict(set)
    known_groups = {}
    known_histories = {}
    counts = {split: Counter() for split in SPLITS}
    histories = {split: set() for split in SPLITS}
    tasks = {split: Counter() for split in SPLITS}
    annotated = {split: Counter() for split in SPLITS}
    added_counts = Counter()

    def write(row, split, key, stream, added):
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        histories[split].add(key)
        counts[split][row["source"]] += 1
        if row["source"] == "m_verified_errors":
            tasks[split][row["task"]] += 1
        if row.get("negative_type"):
            annotated[split][row["negative_type"]] += 1
        if added:
            added_counts[split] += 1

    with ExitStack() as stack:
        writers = {s: stack.enter_context((destination / f"{s}.jsonl").open("w", encoding="utf-8")) for s in SPLITS}
        for split in SPLITS:
            rows = json_rows(base / f"{split}.jsonl")
            for row, eligible in selected_rows(rows, tokenizer):
                key = prompt_hash(row["messages"])
                known_histories[key] = split
                if group := row.get("group"):
                    known_groups[group] = split
                if key in extra_histories:
                    known_pairs[key].add(frozenset((row["chosen"].strip(), row["rejected"].strip())))
                if not eligible:
                    rejected["length"] += 1
                elif blocked.intersection(user_keys(row["messages"])):
                    rejected["heldout"] += 1
                else:
                    write(row, split, key, writers[split], added=False)

        for row in eligible_extra:
            key = prompt_hash(row["messages"])
            pair = frozenset((row["chosen"].strip(), row["rejected"].strip()))
            if pair in known_pairs[key]:
                rejected["supplement_duplicate"] += 1
                continue
            group = row["group"]
            group_split = known_groups.get(group)
            history_split = known_histories.get(key)
            if group_split and history_split and group_split != history_split:
                rejected["supplement_split_conflict"] += 1
                continue
            # TableQA 和 RiSAWOZ 的原模型错答和新标注对共享原材料分组。
            digest = sha256(f"m_verified_errors\n{group}".encode()).digest()
            proposed = "validation" if int.from_bytes(digest[:8], "big") < VALIDATION_THRESHOLD else "train"
            split = group_split or history_split or proposed
            known_groups[group] = known_histories[key] = split
            known_pairs[key].add(pair)
            write(row, split, key, writers[split], added=True)

    if not all(histories.values()) or histories["train"] & histories["validation"]:
        raise ValueError("短答数据存在空划分或训练、验证历史重叠")
    if not annotated["train"]:
        raise ValueError("短答训练集未加入基于公开标注的多轮偏好对")
    manifest = {
        **settings,
        "counts": {s: sum(counts[s].values()) for s in SPLITS},
        "source_counts": counts,
        "unique_histories": {s: len(histories[s]) for s in SPLITS},
        "supplement_added": {s: added_counts[s] for s in SPLITS},
        "supplement_filter": supplemental_counts,
        "annotation_pairs_by_negative": annotated,
        "supplement_rejected_by_length": len(extra) - len(eligible_extra),
        "verified_error_tasks": tasks,
        "discarded": rejected,
        "files_sha256": {s: sha256_file(destination / f"{s}.jsonl") for s in SPLITS},
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/dpo_short_field_updates")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="收集真实错答使用的设备")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    base = ROOT / "data/processed/dpo_expanded"
    raw = ROOT / "data/raw"
    supplement = raw / "dpo_m_multiturn_errors.jsonl"
    tokenizer_path = ROOT / "outputs/tokenizer/tokenizer.json"
    parent = ROOT / load_config(ROOT / DPO_CONFIG, "m")["parent_checkpoint"]
    suites = sorted((ROOT / "data/eval").glob("*.jsonl"))

    with FileLock(str(output) + ".lock"):
        if not base.is_dir():
            subprocess.run([sys.executable, "-m", "src.alignment.dpo.expanded"], cwd=ROOT, check=True)
        parent_digest = sha256_file(parent)
        base_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        base_hashes = {s: sha256_file(base / f"{s}.jsonl") for s in SPLITS}
        tokenizer_digest = sha256_file(tokenizer_path)
        if (base_manifest["files_sha256"] != base_hashes or base_manifest["tokenizer_sha256"] != tokenizer_digest
                or base_manifest["parent_m_sha256"] != parent_digest):
            raise ValueError("扩充偏好数据与当前训练词表、M 权重或原清单不一致")
        if not supplement.is_file():
            subprocess.run([
                sys.executable, "-m", "src.alignment.dpo.pairs", "--multiturn-only",
                "--tables", "2500", "--dialogues", "2500", "--output", str(supplement),
                "--device", args.device,
            ], cwd=ROOT, check=True)
        if not supplement.stat().st_size or any(row["checkpoint_sha256"] != parent_digest for row in json_rows(supplement)):
            raise ValueError(f"多轮错答与当前 M 权重不符，请重新生成 {supplement}")
        for name, digest in SOURCE_DIGESTS.items():
            if not (raw / name).is_file() or sha256_file(raw / name) != digest:
                raise ValueError(f"多轮标注数据源缺失或校验失败：{raw / name}")
        settings = {
            "format_version": 3,
            "max_chosen_tokens": MAX_CHOSEN,
            "max_chosen_minus_rejected": MAX_LONGER,
            "base_files_sha256": base_hashes,
            "supplement_sha256": sha256_file(supplement),
            "annotation_sources_sha256": SOURCE_DIGESTS,
            "tokenizer_sha256": tokenizer_digest,
            "parent_m_sha256": parent_digest,
            "heldout_sha256": {path.name: sha256_file(path) for path in suites},
        }
        if output.exists():
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            if any(manifest.get(key) != value for key, value in settings.items()) or any(
                sha256_file(output / f"{s}.jsonl") != manifest["files_sha256"][s] for s in SPLITS
            ):
                raise ValueError(f"短答数据指纹发生变化，请先移走 {output} 再构建")
        else:
            blocked = {key for suite in suites for row in json_rows(suite) for key in user_keys(row["messages"])}
            tokenizer, _ = load_sft_tokenizer(tokenizer_path)
            with TemporaryDirectory(dir=output.parent, prefix=".dpo-short-") as temp:
                staging = Path(temp) / "dataset"
                staging.mkdir()
                manifest = collect(base, supplement, raw, tokenizer, blocked, settings, staging)
                staging.rename(output)
        print(json.dumps({key: manifest[key] for key in ("counts", "supplement_added", "annotation_pairs_by_negative")},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
