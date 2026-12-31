"""构建公开中文偏好对和专项 M 真实错答的混合数据，按问题或来源材料划分。"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
from itertools import chain, islice
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock

from . import data as base
from ..data import ROOT, identity_text, load_sft_tokenizer, preference_identity
from ..sft.multitask import excluded_prompts, normalized
from ...pretraining.data import sha256_file
from ...utils.training_config import DPO_CONFIG, load_config


CHINESE = re.compile(r"[\u3400-\u9fff]")


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def baseline_rows(directory):
    for split in base.SPLITS:
        for row in json_rows(directory / f"{split}.jsonl"):
            yield "minimind", str(row["source_line"]), {**row, "original_split": split}


def error_rows(path):
    for row in json_rows(path):
        yield "m_verified_errors", row["source_ref"], row


def intact_pairs(records, tokenizer, blocked, counts):
    """完整保留两条回答；同一批内相同文本只分词一次。"""
    records = iter(records)
    cached_lengths = {}
    while block := list(islice(records, 384)):
        pending, unique = [], {}
        for source, ref, record in block:
            stats = counts[source]
            stats["input"] += 1
            try:
                row = base.unpack(record)
            except ValueError as error:
                stats[str(error)] += 1
                continue
            history, good, bad = row["messages"], row["chosen"], row["rejected"]
            if source in {"coig_p", "hh_rlhf_cn_helpful"} and not any(
                    CHINESE.search(m["content"]) for m in history if m["role"] == "user"):
                stats["no_chinese_prompt"] += 1
                continue
            if any(normalized(m["content"]) in blocked for m in history if m["role"] == "user"):
                stats["heldout"] += 1
                continue
            if identity_text(good) == identity_text(bad):
                stats["identical_answers"] += 1
                continue
            equation = base.INTEGER_EQUATION.fullmatch(base.normal(good).replace("−", "-"))
            if equation:
                a, op, b, result = equation.groups()
                if base.OPERATIONS[op](int(a), int(b)) != int(result):
                    stats["incorrect_chosen_equation"] += 1
                    continue
            texts = [m["content"] for m in history] + [good, bad]
            unique.update(dict.fromkeys(texts))
            pending.append((source, ref, record, row, texts))
        if not pending:
            continue
        missing = [t for t in unique if t not in cached_lengths]
        if missing:
            encodings = tokenizer.encode_batch(missing, add_special_tokens=False)
            cached_lengths.update((t, len(e.ids)) for t, e in zip(missing, encodings))
            del encodings
        lengths = {t: cached_lengths[t] for t in unique}
        if len(cached_lengths) > 12000:
            cached_lengths.clear()
        for source, ref, record, row, texts in pending:
            prefix = 2 + 2 * len(row["messages"]) + sum(lengths[t] for t in texts[:-2])
            if prefix + max(lengths[t] for t in texts[-2:]) > 512:
                counts[source]["over_context"] += 1
                continue
            yield source, ref, record, row


def publish(records, output, tokenizer, blocked, settings):
    counts = defaultdict(Counter)
    prompts, comparisons = {}, set()
    threshold = int(2**64 * 0.02)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        with ExitStack() as stack:
            writers = {s: stack.enter_context((stage / f"{s}.jsonl").open("w", encoding="utf-8")) for s in base.SPLITS}
            for source, ref, original, row in intact_pairs(records, tokenizer, blocked, counts):
                key = base.prompt_hash(row["messages"])
                group = original.get("group")
                group_key = hashlib.sha256(f"{source}\n{group}".encode()).hexdigest() if group else key
                proposed = original.get("original_split") or ("validation" if int(group_key[:16], 16) < threshold else "train")
                split = prompts.get(key, proposed)
                if group and split != proposed:
                    counts[source]["group_overlap"] += 1
                    continue
                # 同题可有多种真实偏好；同一对回答只接受一次，仅放在同一划分。
                prompt, a, b = preference_identity(row["messages"], row["chosen"], row["rejected"])
                forward = (prompt, a, b)
                reverse = (prompt, b, a)
                if forward in comparisons or reverse in comparisons:
                    counts[source]["duplicate_or_reversed"] += 1
                    continue
                comparisons.add(forward)
                prompts[key] = split
                row.update(source=source, source_ref=ref)
                for field in ("group", "task", "checkpoint_sha256", "checkpoint_step"):
                    if field in original:
                        row[field] = original[field]
                writers[split].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts[source][split] += 1
                if len(comparisons) % 50000 == 0:
                    print(f"已保留 {len(comparisons):,} 对，当前来源 {source}", flush=True)
        totals = sum(counts.values(), Counter())
        if not totals["train"] or not totals["validation"]:
            raise ValueError("训练或验证划分为空")
        manifest = {**settings, "counts": dict(totals), "source_counts": dict(counts),
                    "unique_histories": dict(Counter(prompts.values())),
                    "files_sha256": {s: sha256_file(stage / f"{s}.jsonl") for s in base.SPLITS}}
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        stage.rename(output)
    return manifest


def main():
    from .data import download_public, public_files, public_pairs

    raw = ROOT / "data/raw"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/dpo_expanded")
    output = parser.parse_args().output_dir.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    tokenizer_path = ROOT / "outputs/tokenizer/tokenizer.json"
    evaluations = [ROOT / "data/eval" / name for name in ("multitask_22_zh.jsonl", "multitask_zh.jsonl")]
    with FileLock(str(output) + ".lock"):
        old = ROOT / "data/processed/dpo"
        old_manifest = base.prepare(base.minimind_source(), tokenizer_path, old, 512, 0.02, evaluations)
        download_public(raw)
        errors = raw / "dpo_m_verified_errors.jsonl"
        if not errors.is_file():
            subprocess.run([sys.executable, "-m", "src.alignment.dpo.pairs"], cwd=ROOT, check=True)
        parent = ROOT / load_config(ROOT / DPO_CONFIG, "m")["parent_checkpoint"]
        parent_digest = sha256_file(parent)
        if not errors.stat().st_size or any(r["checkpoint_sha256"] != parent_digest for r in json_rows(errors)):
            raise ValueError("专项错答与当前 M 权重不符，请重新生成 dpo_m_verified_errors.jsonl")
        settings = {"format_version": 1, "max_seq_len": 512, "validation_ratio": 0.02,
                    "parent_m_sha256": parent_digest, "tokenizer_sha256": sha256_file(tokenizer_path),
                    "baseline_sha256": old_manifest["files_sha256"],
                    "sources_sha256": {p.name: sha256_file(p) for p in [*public_files(raw), errors]},
                    "heldout_sha256": {p.name: sha256_file(p) for p in [
                        *evaluations, *(raw/f"{name}.parquet" for name in ("eval_tasks", "sft_heldout", "sft_small"))]}}
        if output.exists():
            m = json.loads((output / "manifest.json").read_text())
            if any(m.get(k) != v for k, v in settings.items()) or any(
                    sha256_file(output / f"{s}.jsonl") != m["files_sha256"][s] for s in base.SPLITS):
                raise ValueError(f"数据指纹发生变化，请先移走 {output} 再构建")
        else:
            tok, _ = load_sft_tokenizer(tokenizer_path)
            blocked = excluded_prompts(ROOT)
            print(f"开始过滤偏好对，隔离 {len(blocked):,} 个留出提示。", flush=True)
            rows = chain(baseline_rows(old), error_rows(errors), public_pairs(raw))
            m = publish(rows, output, tok, blocked, settings)
        print(json.dumps({k: m[k] for k in ("counts", "unique_histories", "source_counts")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
