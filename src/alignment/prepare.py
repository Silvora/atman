"""合并 M 的三阶段训练数据，保留公开资料出处和按原记录划分的留出题。"""

from collections import Counter
from contextlib import ExitStack
from itertools import combinations, pairwise
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq

from .sources.structured import pick
from .data import ROOT, load_sft_tokenizer, preference_identity
from .dpo.pairs import TABLEQA, json_text, table_value
from .sft.multitask import normalized, user_keys
from .evaluate import encode_history
from .dpo.data import prompt_hash
from .sources.math import rows as math_rows
from ..pretraining.data import sha256_file


RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
OUTPUT = PROCESSED / "alignment"
LEGACY_OUTPUT = PROCESSED / "alignment_m"
BASE_SFT = RAW / "sft_small.parquet"
BASE_SPECIALTY = RAW / "sft_multitask_full_zh.parquet"
BASE_DPO = PROCESSED / "dpo_short_multiturn"
CORRECTIONS = PROCESSED / "sft_correction_m/train.parquet"
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
SUITES = sorted((ROOT / "data/eval").glob("*.jsonl"))


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def message(role, content):
    return {"role": role, "content": content}


def general_rows(blocked):
    seen = set()
    for row in math_rows(RAW / "math23k_train.json"):
        key = normalized(row["original_prompt"])
        if key in blocked or key in seen:
            continue
        seen.add(key)
        yield {"messages": row["messages"], "source": row["source"]}

    # 从银行问句的原始意图标签取样，每个无序问句对只出现一次。
    size = "bq_corpus"
    with ZipFile(RAW / f"{size}.zip") as archive, archive.open(f"{size}/train.tsv") as stream:
        for line in stream:
            fields = line.decode("utf-8-sig").rstrip("\r\n").split("\t")
            if len(fields) != 3:
                continue
            first, second, label = fields
            keys = tuple(sorted(map(normalized, (first, second))))
            if (label not in ("0", "1") or not all(keys) or keys[0] == keys[1]
                    or any(len(s) > 80 for s in (first, second))
                    or blocked.intersection(keys) or keys in seen or pick("|".join(keys)) % 4 != 0):
                continue
            seen.add(keys)
            style = pick("bq/" + first) % 2
            if style:
                prompt = f"判断下面两条银行咨询的意图是否相同，只输出「相同」或「不同」。\n甲：{first}\n乙：{second}"
                answer = "相同" if label == "1" else "不同"
            else:
                prompt = f"这两句话在问同一个问题吗？\n「{first}」\n「{second}」\n请只回答是或否。"
                answer = "是" if label == "1" else "否"
            yield {"messages": [message("user", prompt), message("assistant", answer)], "source": size}


def json_pairs(group, source, ref, old, updates, alias):
    """更新两个字段。第三个字段只能从先前记录读取，键名可以按输出要求重命名。"""
    replacements = dict(updates)
    result = {alias[k]: replacements.get(k, v) for k, v in old.items()}
    retained = next(k for k in old if k not in replacements)
    seen = [k for k in old if k != retained]
    display = "；".join(f"{key}是{value}" for key, value in old.items())
    edits = "，".join(f"把{key}改成{value}" for key, value in updates)
    keys = "、".join(f"「{target}」对应{key}（{'整数' if type(v) is int else '字符串'}）"
                     for (key, v), target in zip(old.items(), alias.values()))
    rejected = dict(result)
    style = pick("wording:" + ref) % 3
    if style == 0:
        first, last = (f"登记一下。{display}。先告诉我{seen[0]}。",
                       f"{edits}，没提到的保持原值。请输出 JSON 对象，字段为{keys}。")
        rejected[alias[seen[0]]] = old[seen[0]]
    elif style == 1:
        first, last = (f"这是目前的记录：{json_text(old)}。请回显{seen[0]}。",
                       f"收到更正：{json_text(replacements)}。合并到上一条记录，只返回完整 JSON，字段为{keys}。")
        del rejected[alias[retained]]
    else:
        first, last = (f"存一下原始信息：{display}。先报一下{seen[0]}。",
                       f"{edits}。其余照原来的记录，最后给我一个 JSON，不写解释。字段为{keys}。")
        rejected[alias[seen[1]]] = old[seen[1]]
    yield {
        "source": source, "source_ref": ref, "group": group, "task": "多轮 JSON 多字段修改",
        "messages": [message("user", first), message("assistant", str(old[seen[0]])), message("user", last)],
        "chosen": json_text(result), "rejected": json_text(rejected), "negative_type": "partial_or_stale_update",
    }


def identifier_pairs(group, source, ref, label, fields):
    """同一记录的两个字段都生成问法，交叉使用字段顺序及前后轮次。"""
    if len({v for _, v in fields}) != 2:
        return
    for order in (fields, fields[::-1]):
        display = "，".join(f"{k}为{v}" for k, v in order)
        first, second = order
        introduction = f"{label}：{display}。"
        for requested, distractor in ((first, second), (second, first)):
            yield {"source": source, "source_ref": ref, "group": group, "task": "区分相近编号",
                   "messages": [message("user", introduction + f"只抄{requested[0]}，每一位按原样保留。")],
                   "chosen": requested[1], "rejected": distractor[1], "negative_type": "wrong_identifier"}
        yield {"source": source, "source_ref": ref, "group": group, "task": "多轮编号追问",
               "messages": [message("user", introduction + f"请先抄{first[0]}。"),
                            message("assistant", first[1]), message("user", f"那{second[0]}呢？只给编号。")],
               "chosen": second[1], "rejected": first[1], "negative_type": "previous_identifier"}


def table_pairs():
    for table in json_rows(RAW / TABLEQA):
        headers = [str(key).strip() for key in table["header"]]
        fields = [i for i, name in enumerate(headers) if re.fullmatch(r"[\w（）()·\- /%]{1,22}", name)
                  and re.search(r"[\u3400-\u9fff]", name)]
        if len(fields) < 3 or len(set(headers)) != len(headers):
            continue
        group = "tableqa:" + table["id"]
        values = [[table_value(v) for v in r] for r in table["rows"] if len(r) == len(headers)]
        wrote_json = wrote_codes = False
        for index, (old, new) in enumerate(pairwise(values)):
            ref = f"{table['id']}|adjacent={index}"
            if not wrote_json:
                changed = [i for i in fields if old[i] is not None and type(old[i]) is type(new[i]) and old[i] != new[i]]
                available = [i for i in fields if old[i] is not None]
                if len(changed) >= 2 and len(available) >= 3:
                    start = pick(ref) % len(changed)
                    updates = changed[start], changed[(start + 1) % len(changed)]
                    kept = [i for i in available if i not in updates]
                    keys = sorted((*updates, kept[pick("keep" + ref) % len(kept)]))
                    alias = {headers[i]: headers[i] for i in keys}
                    if pick("alias" + ref) % 3 == 0:
                        alias = {headers[i]: f"字段{j}" for j, i in enumerate(keys, 1)}
                    yield from json_pairs(group, TABLEQA, ref, {headers[i]: old[i] for i in keys},
                                          [(headers[i], new[i]) for i in updates], alias)
                    wrote_json = True
            if not wrote_codes:
                codes = [(headers[i], old[i]) for i in fields if isinstance(old[i], str)
                         and re.fullmatch(r"[0-9]{3,9}", old[i])]
                for pair in combinations(codes, 2):
                    if pair[0][1] != pair[1][1]:
                        yield from identifier_pairs(group, TABLEQA, ref, "档案表节选", pair)
                        wrote_codes = True
                        break
            if wrote_json and wrote_codes:
                break


def record_pairs():
    path = RAW / "public_notice_records.jsonl"
    previous = {}
    for row in json_rows(path):
        if row["source"] != "lcsd_event_notice" or not row.get("titlec"):
            continue
        title = row["titlec"]
        code, venue_code = row["id"], row.get("venueid", "")
        if not all(re.fullmatch(r"[0-9]{3,9}", value) for value in (code, venue_code)):
            continue
        group = "event-venue:" + venue_code
        label = "节目公告登记"
        identifiers = (("活动编号", code), ("场地编号", venue_code))
        if pick("display-width:" + code) % 3 == 0:
            width = max(len(code), len(venue_code)) + 1
            label = f"节目归档（编号统一显示为{width}位）"
            identifiers = tuple((field, value.zfill(width)) for field, value in identifiers)
        yield from identifier_pairs(group, path.name, code, label, identifiers)
        fields = {"节目": title, "场次": row.get("predateC", ""), "地点": row.get("venue", "")}
        if not all(2 <= len(value) <= 72 and "\n" not in value for value in fields.values()):
            continue
        old = previous.get(group)
        if old and old["地点"] == fields["地点"] and all(old[k] != fields[k] for k in ("节目", "场次")):
            yield from json_pairs(group, path.name, code, old, [(k, fields[k]) for k in ("节目", "场次")],
                                  {"节目": "活动名称", "场次": "日期时间", "地点": "会场"})
        previous[group] = fields

    path = RAW / "cn_rail_lines.json"
    seen = set()
    for stations in json.loads(path.read_text(encoding="utf-8")).values():
        for record in stations:
            if len(record) < 7:
                continue
            _, name, _, telegram, tmis, *_ = record
            telegram = telegram.removeprefix("-")
            if (name, tmis) in seen or not (re.fullmatch(r"[A-Z]{3}", telegram) and re.fullmatch(r"[0-9]{5}", tmis)):
                continue
            seen.add((name, tmis))
            yield from identifier_pairs("rail:" + tmis, path.name, tmis, f"{name}车站档案",
                                        (("电报码", telegram), ("TMIS码", tmis)))


def read_parquet(path):
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=4096):
            yield from batch.to_pylist()


def append_parquet(base, added, destination):
    """批量复制基础语料，保留源 Parquet 的字段类型及普通路径。"""
    with pq.ParquetFile(base) as original:
        schema = original.schema_arrow.remove_metadata()
        with pq.ParquetWriter(destination, schema, compression="zstd") as writer:
            for batch in original.iter_batches(batch_size=4096):
                writer.write_batch(batch.replace_schema_metadata(None))
            if added:
                writer.write_table(pa.Table.from_pylist(added, schema=schema))


def reformat(row):
    return {"messages": [*row["messages"], message("assistant", row["chosen"])],
            "source": row["source"], "source_ref": row["source_ref"], "task": row["task"]}


def fits(row, tokenizer, ids):
    prompt = len(encode_history(row["messages"], tokenizer, ids))
    a, b = (enc.ids for enc in tokenizer.encode_batch([row["chosen"], row["rejected"]], add_special_tokens=False))
    return a != b and len(a) <= 128 and prompt + max(len(a), len(b)) <= 512


def prepare(staged):
    blocked = {key for path in SUITES for row in json_rows(path) for key in user_keys(row["messages"])}
    evaluation = list(read_parquet(RAW / "sft_heldout.parquet"))
    blocked.update(key for row in evaluation for key in user_keys(row["messages"]))
    general = list(general_rows(blocked))
    append_parquet(BASE_SFT, general, staged / "general.parquet")

    val_groups = {r.get("group") for base in (BASE_DPO, PROCESSED / "dpo_short_field_updates")
                  for r in json_rows(base / "validation.jsonl")}
    old_histories = {prompt_hash(r["messages"]) for split in ("train", "validation")
                     for r in json_rows(BASE_DPO / f"{split}.jsonl")}
    specialty = []
    for row in read_parquet(CORRECTIONS):
        if row["selection"] != "specialty_replay" and not blocked.intersection(user_keys(row["messages"])):
            specialty.append({k: row[k] for k in ("messages", "task", "source", "source_ref")})
    correction_count = len(specialty)
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    seen = set(old_histories) | {prompt_hash(r["messages"][:-1]) for r in specialty}
    counts = Counter()
    evaluation_groups = set()
    base_train_groups = set()
    # 数据来源组决定用途，同一原记录的近似问法不会跨入三个新增子集。
    with ExitStack() as stack:
        files = {split: stack.enter_context((staged / f"{split}.jsonl").open("w", encoding="utf-8"))
                 for split in ("train", "validation", "heldout")}
        seen_preferences = set()
        for split in ("validation", "train"):
            for row in json_rows(BASE_DPO / f"{split}.jsonl"):
                key = preference_identity(row["messages"], row["chosen"], row["rejected"])
                if key[1] == key[2] or key in seen_preferences:
                    counts[f"dpo_removed_{split}"] += 1
                    continue
                seen_preferences.add(key)
                files[split].write(json_text(row) + "\n")
                counts[f"dpo_base_{split}"] += 1
                if split == "train" and row.get("group"):
                    base_train_groups.add(row["group"])
        for rows in (table_pairs(), record_pairs()):
            for row in rows:
                group = row["group"]
                key = prompt_hash(row["messages"])
                if (group in val_groups or key in seen or blocked.intersection(user_keys(row["messages"]))
                        or not fits(row, tokenizer, ids)):
                    continue
                seen.add(key)
                bucket = 30 if group in base_train_groups else pick("alignment-m/" + group) % 100
                if bucket < 4:
                    # 每类题每个来源组保留一个用例，避免同一记录的多个变体拉高分数。
                    eval_key = (row["task"], group)
                    if eval_key in evaluation_groups:
                        continue
                    evaluation_groups.add(eval_key)
                    expected = json.loads(row["chosen"]) if row["task"] == "多轮 JSON 多字段修改" else row["chosen"]
                    case = {"id": key[:20], "category": row["task"], "messages": row["messages"], "expected": expected,
                            "group": group, "source": row["source"], "source_ref": row["source_ref"]}
                    files["heldout"].write(json_text(case) + "\n")
                    counts["heldout"] += 1
                elif bucket < 30:
                    split = "validation" if bucket < 6 else "train"
                    files[split].write(json_text(row) + "\n")
                    counts[f"dpo_added_{split}"] += 1
                else:
                    specialty.append(reformat(row))
                    counts["specialty_new"] += 1
                counts[f"source/{row['source']}/{row['task']}"] += 1
    append_parquet(BASE_SPECIALTY, specialty, staged / "specialty.parquet")

    counts.update({"general_added": len(general), "specialty_previous_correction": correction_count})
    stats = {
        "counts": dict(counts),
        "general_added_by_source": dict(Counter(r["source"] for r in general)),
        "specialty_added_by_task": dict(Counter(r["task"] for r in specialty)),
        "outputs_sha256": {path.name: sha256_file(path) for path in sorted(staged.iterdir())},
    }
    if not all(counts[k] for k in ("general_added", "specialty_new", "dpo_added_train", "dpo_added_validation", "heldout")):
        raise ValueError(f"数据构建缺少必要子集：{counts}")
    (staged / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT) + ".lock"):
        if not OUTPUT.exists() and LEGACY_OUTPUT.exists():
            with FileLock(str(LEGACY_OUTPUT) + ".lock"):
                LEGACY_OUTPUT.rename(OUTPUT)
        if OUTPUT.exists():
            manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
            for name, expected in manifest["outputs_sha256"].items():
                if sha256_file(OUTPUT / name) != expected:
                    raise ValueError(f"现有数据校验失败：{OUTPUT / name}")
        else:
            with TemporaryDirectory(prefix=".alignment-m-", dir=OUTPUT.parent) as temporary:
                staged = Path(temporary) / "data"
                staged.mkdir()
                manifest = prepare(staged)
                staged.rename(OUTPUT)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
