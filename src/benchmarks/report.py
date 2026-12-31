"""两类评测使用相同的报告结构。全部题目完成后再原子替换上次报告。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..pretraining.data import sha256_file


def metadata(checkpoint, suite, max_new_tokens, device):
    return {
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "suite": str(suite), "suite_sha256": sha256_file(suite),
        "max_new_tokens": max_new_tokens, "decoding": "greedy-fp32", "device": device,
    }


def write_report(output, meta, rows, summarize):
    groups = {}
    for row in rows:
        groups.setdefault(row["category"], []).append(row)
    result = {
        "meta": meta, "summary": summarize(rows),
        "by_category": {name: summarize(group) for name, group in groups.items()},
        "cases": rows,
    }
    write_json(output, result)
    return result["summary"]


def write_json(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".benchmark-") as temp:
        staged = Path(temp) / "report.json"
        staged.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output)
