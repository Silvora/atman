"""从公开记录复核已有偏好对，生成各规格共用的 DPO 划分。"""

from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from ...pretraining.data import sha256_file
from ..data import ROOT, preference_identity
from .pairs import RISAWOZ, TABLEQA, state_pairs, table_pairs as annotated_table_pairs
from ..prepare import OUTPUT as ALIGNMENT, RAW, json_rows, record_pairs, table_pairs
from .data import SPLITS, prompt_hash


OUTPUT = ALIGNMENT.with_name("dpo_shared")
SOURCES = (ALIGNMENT, ALIGNMENT.with_name("dpo_expanded"))
RECORD_FILES = (TABLEQA, RISAWOZ, "public_notice_records.jsonl", "cn_rail_lines.json")
FORMAT_VERSION = 2


def record_key(row, source):
    return (source, row["source_ref"], row["task"], row["negative_type"],
            tuple((m["role"], m["content"]) for m in row["messages"]), row["chosen"], row["rejected"])


def verified_record_keys():
    """从原表、公告、铁路记录和对话槽位标注重算偏好对。"""
    keys = {record_key(row, row["source"]) for batch in (table_pairs(), record_pairs()) for row in batch}
    keys.update(record_key(row, f"annotated_{row['source']}")
                for batch in (annotated_table_pairs(RAW), state_pairs(RAW)) for row in batch)
    return keys


def rows(sources):
    for split in ("validation", "train"):
        for source in sources:
            for row in json_rows(source / f"{split}.jsonl"):
                yield split, row


def validation_histories(candidates):
    """原验证数据优先，同一历史和同一来源组的样本一并划入验证。"""
    heldout = set()
    groups_by_prompt, prompts_by_group = defaultdict(set), defaultdict(set)
    for split, row in candidates:
        group = row.get("group")
        if split != "validation" and not group:
            continue
        prompt = prompt_hash(row["messages"])
        if split == "validation":
            heldout.add(prompt)
        if group:
            # 两个表格构建器可能引用同一张原表，合并后仍按原数据集划分。
            group_key = (row["source"].removeprefix("annotated_"), group)
            groups_by_prompt[prompt].add(group_key)
            prompts_by_group[group_key].add(prompt)

    pending = list(heldout)
    visited = set()
    while pending:
        for group in groups_by_prompt.get(pending.pop(), ()):
            if group not in visited:
                visited.add(group)
                linked = prompts_by_group[group] - heldout
                heldout.update(linked)
                pending.extend(linked)
    return heldout


def publish(sources, staged):
    verified = verified_record_keys()
    candidates, excluded = [], defaultdict(Counter)
    for split, row in rows(sources):
        if row.get("task") and row.get("negative_type") and record_key(row, row["source"]) in verified:
            candidates.append((split, row))
        else:
            excluded[row["source"]][split] += 1
    del verified
    heldout = validation_histories(candidates)
    signs, conflicts = {}, set()
    counts = Counter()
    # 一次扫描同时发现重复与优劣方向互相冲突的偏好。冲突的两种标注都排除。
    for _, row in candidates:
        history, chosen, rejected = preference_identity(row["messages"], row["chosen"], row["rejected"])
        if chosen == rejected:
            continue
        direction = chosen < rejected
        key = (history, min(chosen, rejected), max(chosen, rejected))
        if signs.setdefault(key, direction) != direction:
            conflicts.add(key)
    del signs

    seen = set()
    by_source = defaultdict(Counter)
    with ExitStack() as stack:
        writers = {split: stack.enter_context((staged / f"{split}.jsonl").open("w", encoding="utf-8"))
                   for split in SPLITS}
        for old_split, row in candidates:
            history, chosen, rejected = preference_identity(row["messages"], row["chosen"], row["rejected"])
            key = (history, min(chosen, rejected), max(chosen, rejected))
            if chosen == rejected:
                counts["identical_answers"] += 1
            elif key in conflicts:
                counts["contradictory_rows"] += 1
            elif key in seen:
                counts["duplicate_rows"] += 1
            else:
                seen.add(key)
                split = "validation" if prompt_hash(row["messages"]) in heldout else "train"
                counts["moved_to_validation"] += old_split == "train" and split == "validation"
                writers[split].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts[split] += 1
                by_source[row["source"]][split] += 1
    if not all(counts[split] for split in SPLITS):
        raise ValueError("合并后 DPO 训练集或验证集为空")
    return {"counts": dict(counts), "source_counts": dict(by_source), "excluded_by_source": dict(excluded),
            "files_sha256": {split: sha256_file(staged / f"{split}.jsonl") for split in SPLITS}}


def main():
    if not ALIGNMENT.is_dir():
        from ..prepare import main as prepare_alignment
        prepare_alignment()
    if not SOURCES[1].is_dir():
        from .expanded import main as prepare_expanded
        prepare_expanded()
    files = [source / f"{split}.jsonl" for source in SOURCES for split in SPLITS]
    with FileLock(str(OUTPUT) + ".lock"):
        settings = {"format_version": FORMAT_VERSION,
                    "inputs_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in files},
                    "record_files_sha256": {name: sha256_file(RAW / name) for name in RECORD_FILES}}
        manifest_path = OUTPUT / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
        if any(manifest.get(key) != value for key, value in settings.items()):
            with TemporaryDirectory(prefix=".dpo-shared-", dir=OUTPUT.parent) as temporary:
                staged = Path(temporary)
                manifest = {**settings, **publish(SOURCES, staged)}
                (staged / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                OUTPUT.mkdir(exist_ok=True)
                for name in ("train.jsonl", "validation.jsonl", "manifest.json"):
                    (staged / name).replace(OUTPUT / name)
        for split, digest in manifest["files_sha256"].items():
            if sha256_file(OUTPUT / f"{split}.jsonl") != digest:
                raise ValueError(f"共享 DPO 数据校验失败：{split}")
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
