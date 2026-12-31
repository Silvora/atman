"""从公开标注和 S、M 模型实测错答构建可核验的偏好对。"""

import argparse
import csv
import json
import random
import re
from collections import Counter
from itertools import chain, combinations, islice, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from filelock import FileLock

from ...model import AtmanLM, ModelConfig
from ...pretraining.data import sha256_file
from ...utils.training_config import DPO_CONFIG, load_config
from ..sources.writing import request_revisions, revision_examples
from ..data import ROOT, load_sft_tokenizer
from ..sft.multitask import excluded_prompts, normalized, user_keys
from ...utils.generation import encode_history, evaluate_batch
from ..sources.structured import PHONE, TRAIN_MEMBER, belief, pick, text, record_bucket


RAW = ROOT / "data/raw"
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
# 与 scripts/download_data.sh 中固定版本的校验一致。
SOURCES = {
    "tableqa_train_tables.jsonl": "251b8240f8cf1ef5341a44023fabd33c289b4e33ce09690650508f730924de67",
    "risawoz_dst.zip": "c149447ec9f9bd12d4f0d7e979161f5a1140c51ae68223451c25c7cad1a0d2cb",
}


def pair_candidate(task, source, ref, group, history, question, answer):
    return {"task": task, "source": source, "source_ref": ref, "group": group,
            "messages": [*history, {"role": "user", "content": question}], "expected": answer}


def table_candidates(raw, tables, *, both_directions=False):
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
        if both_directions:
            history = [
                {"role": "user", "content": f"{body}先抄录“{g}”。"},
                {"role": "assistant", "content": y},
            ]
            yield pair_candidate("多轮字段追问", source, ref + "|reverse", group, history,
                                 f"根据刚才的表格，只写“{f}”的数值。", x)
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
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model", choices=("s", "m"), default="m")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tables", type=int, default=320, help="最多抽取多少张独立训练表")
    parser.add_argument("--dialogues", type=int, default=220, help="最多抽取多少段独立的真实改口对话")
    parser.add_argument("--multiturn-only", action="store_true", help="只收集有历史的字段追问和多轮修改")
    args = parser.parse_args()
    args.output = args.output or RAW / f"dpo_{args.model}_verified_errors.jsonl"
    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = ROOT / load_config(ROOT / DPO_CONFIG, args.model)["parent_checkpoint"]
    if min(args.tables, args.dialogues) < 1:
        parser.error("请指定正的原表、对话采样数")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for name, digest in SOURCES.items():
        if sha256_file(RAW / name) != digest:
            raise ValueError(f"公开训练源校验失败：{name}")
    fingerprint = sha256_file(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if (state["stage"] not in ("targeted_sft", "sft") or state["model_config"]["size"] != args.model
            or state["tokenizer_sha256"] != sha256_file(TOKENIZER)):
        raise ValueError("需要与当前规格和词表一致的 SFT 权重")
    model = AtmanLM(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    model.eval().to(args.device)
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    blocked = excluded_prompts(ROOT)
    counts = Counter()
    # 不在保留题上生成负例，采集额度只统计 DPO 训练记录。
    table_cases = islice((c for c in table_candidates(RAW, None)
                          if 6 <= record_bucket(c["group"]) < 30), args.tables)
    if args.multiturn_only:
        table_cases = (case for case in table_cases if len(case["messages"]) > 1)
    cases = [*table_cases, *revision_candidates(RAW, args.dialogues)]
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
                    item.update(model_size=args.model, chosen=chosen, rejected=rejected, source_sha256=SOURCES[item["source"]],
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


# 由公开标注构建的偏好对

FCGEC = "fcgec_train_filtered.json"
RISAWOZ = "risawoz_dst.zip"
TABLEQA = "tableqa_train_tables.jsonl"
STREETS = "cn_statistical_streets.csv"
SOURCE_DIGESTS = {
    **SOURCES,
    FCGEC: "d0a4ce3826935be6d84f6421c1cabb9a93a0792d77c9da48b2543fc6872600dd",
    STREETS: "831dc1c483079cee166717118e57f4b69ef6212c699dbd4bff868b59513ac14b",
}
UNSPECIFIED = {"随便", "不限", "不在意", "不知道", "无所谓", "没有要求", "任意", "dontcare"}
TABLE_TEXT = re.compile(r"[\w\-· ]{1,20}")
CHINESE = re.compile(r"[\u3400-\u9fff]")


def preference(source, ref, group, task, history, chosen, rejected, reason, originals=()):
    return {
        "source": source, "source_ref": ref, "source_sha256": SOURCE_DIGESTS[source],
        "group": group, "task": task, "messages": history, "chosen": chosen,
        "rejected": rejected, "negative_type": reason, "original_prompts": originals,
    }


def table_pairs(raw):
    for case in table_candidates(raw, None, both_directions=True):
        if case["task"] != "多轮字段追问":
            continue
        history = case["messages"]
        yield preference(TABLEQA, case["source_ref"], case["group"], case["task"],
                         history, case["expected"], history[1]["content"], "previous_field")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def table_value(value):
    if type(value) is int and abs(value) < 10**8:
        return value
    if type(value) is float and value.is_integer() and abs(value) < 10**8:
        return int(value)
    if isinstance(value, str) and TABLE_TEXT.fullmatch(value.strip()) and not PHONE.search(value):
        return value.strip()
    return None


def table_updates(raw):
    """每张表选一组相邻记录，改两列，并保留只出现在历史中的整数。"""
    with (raw / TABLEQA).open(encoding="utf-8") as stream:
        for line in stream:
            table = json.loads(line)
            ident = table["id"]
            headers = [str(field).strip() for field in table["header"]]
            if len(headers) != len(set(headers)) or not all(len(row) == len(headers) for row in table["rows"]):
                continue
            fields = [i for i, field in enumerate(headers) if TABLE_TEXT.fullmatch(field) and CHINESE.search(field)]
            values = [[table_value(value) for value in row] for row in table["rows"]]
            for index, (first, second) in enumerate(pairwise(values)):
                changed = [i for i in fields if first[i] is not None and second[i] is not None
                           and type(first[i]) is type(second[i]) and first[i] != second[i]]
                kept = [i for i in fields if type(first[i]) is int and first[i] == second[i]]
                if len(changed) < 2 or not kept:
                    continue
                offset = pick(ident) % len(changed)
                replace = [changed[offset], changed[(offset + 1) % len(changed)]]
                preserve = kept[pick(ident + "|kept") % len(kept)]
                ordered = sorted([*replace, preserve])
                old = {headers[i]: first[i] for i in ordered}
                final = {headers[i]: second[i] for i in ordered}
                if pick(ident + "|format") % 2:
                    original = "，".join(f"{field}为{value}" for field, value in old.items())
                    changes = "，".join(f"把{headers[i]}改为{second[i]}" for i in replace)
                else:
                    original = json_text(old)
                    changes = "把登记中的两项改为" + json_text({headers[i]: second[i] for i in replace})
                field_types = "、".join(f"{headers[i]}用{'整数' if type(second[i]) is int else '字符串'}" for i in ordered)
                history = [
                    {"role": "user", "content": f"这份登记先记下来：{original}。请先确认{headers[preserve]}。"},
                    {"role": "assistant", "content": str(first[preserve])},
                    {"role": "user", "content": f"{changes}，其余照旧。只输出含全部三个原字段的 JSON 对象，{field_types}。"},
                ]
                ref = f"{ident}|rows={index},{index + 1}|update={replace[0]},{replace[1]}|keep={preserve}"
                stale = {**final, headers[replace[0]]: first[replace[0]]}
                for rejected, reason in (
                    (json_text(stale), "json_partial_update"),
                    (str(first[preserve]), "json_scalar_instead_of_object"),
                ):
                    yield preference(TABLEQA, ref, "tableqa:" + ident, "多轮 JSON 多字段修改",
                                     history, json_text(final), rejected, reason)
                break


def street_code_pairs(raw):
    """每个县级代码选一份原记录，后四位按公开代码原样保留。"""
    with (raw / STREETS).open(encoding="utf-8-sig", newline="") as stream:
        seen_areas = set()
        for record in csv.DictReader(stream):
            street, area, name = record["code"], record["areaCode"], record["name"].strip()
            if (area in seen_areas or not TABLE_TEXT.fullmatch(name)
                    or not re.fullmatch(r"[0-9]{9}", street) or not re.fullmatch(r"[0-9]{6}", area)):
                continue
            values = [("乡级区划码后四位", street[-4:]), ("县级区划码后四位", area[-4:])]
            if values[0][1] == values[1][1]:
                continue
            seen_areas.add(area)
            for order in (values, values[::-1]):
                (first_name, first), (second_name, second) = order
                note = f"{name}登记着{first_name}为{first}，{second_name}为{second}。"
                for field, good, bad in ((first_name, first, second), (second_name, second, first)):
                    history = [{"role": "user", "content": f"{note}只写{field}，保留全部四位。"}]
                    yield preference(STREETS, street, "street-area:" + area, "区分相近编号",
                                     history, good, bad, "wrong_identifier")
                history = [
                    {"role": "user", "content": f"{note}先把{first_name}抄下来。"},
                    {"role": "assistant", "content": first},
                    {"role": "user", "content": f"请再给出{second_name}，只写四位数字。"},
                ]
                yield preference(STREETS, street, "street-area:" + area, "区分相近编号",
                                 history, second, first, "identifier_from_previous_turn")
                if second.startswith("0"):
                    yield preference(STREETS, street, "street-area:" + area, "区分相近编号",
                                     history, second, str(int(second)), "dropped_leading_zero")


def edit_pairs(raw):
    for row in revision_examples(raw):
        ref = row["source_ref"]
        draft = row["original_prompt"]
        yield preference(FCGEC, ref, "fcgec:" + ref.split(":", 1)[0], "多轮修改",
                         row["messages"][:-1], row["messages"][-1]["content"], draft,
                         "unedited_draft", (draft,))


def state_pairs(raw):
    with ZipFile(raw / RISAWOZ) as archive, archive.open(TRAIN_MEMBER) as stream:
        dialogues = json.load(stream)
    for dialogue in dialogues:
        ident = dialogue["dialogue_idx"]
        turns = dialogue["dialogue"]
        mentions = {}
        history = []
        seen = set()
        for index, turn in enumerate(turns):
            user = text(turn["transcript"])
            if not user:
                break
            history.append({"role": "user", "content": user})
            current = belief(turn)
            # 同一槽位必须有用户明确说过的旧值和新值，并与各自轮次的状态标注相符。
            previous = mentions.copy()
            for key, value in turn["turn_label"]:
                value = text(value)
                if current.get(key) == value and value in user and 1 <= len(value) <= 24 and value not in UNSPECIFIED:
                    mentions[key] = (index, value)
            context = history[max(0, 2 * (index - 4)):]
            if index and not any(PHONE.search(message["content"]) for message in context):
                for key, (at, chosen) in mentions.items():
                    before = previous.get(key)
                    if not before or at != index:
                        continue
                    earlier, rejected = before
                    fact = (key, rejected, chosen)
                    if earlier < index - 4 or normalized(chosen) == normalized(rejected) or fact in seen:
                        continue
                    domain, slot = key.split("-", 1)
                    ref = f"{ident}|turns={earlier}-{index}|slot={key}"
                    # 保留用户最新原话，再接上格式明确的查询，角色轮次保持交替。
                    prompt = f"请只写我刚改后的{domain}的{slot}。"
                    seen.add(fact)
                    yield preference(RISAWOZ, ref, "risawoz:" + ident, "多轮修改",
                                     [*context[:-1], {"role": "user", "content": user + "\n" + prompt}],
                                     chosen, rejected, "stale_slot", (user,))
                    # 若另一个同域槽有明确的旧轮次标注，保留它来考查局部更新。
                    for other_key, (other_at, other_value) in previous.items():
                        other_domain, other_slot = other_key.split("-", 1)
                        if (other_domain == domain and other_slot != slot and index - 4 <= other_at < index
                                and current.get(other_key) == other_value and other_value not in (chosen, rejected)
                                and mentions.get(other_key) == (other_at, other_value)):
                            prompt = f"按当前要求输出{domain}的{slot}和{other_slot}，只输出 JSON，两项的值均用字符串。"
                            good = json.dumps({slot: chosen, other_slot: other_value}, ensure_ascii=False, separators=(",", ":"))
                            bad = json.dumps({slot: rejected, other_slot: other_value}, ensure_ascii=False, separators=(",", ":"))
                            yield preference(RISAWOZ, ref + "|json", "risawoz:" + ident, "多轮修改",
                                             [*context[:-1], {"role": "user", "content": user + "\n" + prompt}],
                                             good, bad, "stale_slot_json", (user,))
                            break
            if index + 1 < len(turns):
                reply = text(turns[index + 1]["system_transcript"])
                if not reply:
                    break
                history.append({"role": "assistant", "content": reply})


def annotated_rows(raw, blocked):
    for record in chain(table_pairs(raw), edit_pairs(raw), state_pairs(raw), table_updates(raw), street_code_pairs(raw)):
        originals = record.pop("original_prompts")
        if blocked.intersection(map(normalized, originals)) or blocked.intersection(user_keys(record["messages"])):
            continue
        source = "annotated_" + record["source"]
        yield source, record["source_ref"], record


if __name__ == "__main__":
    main()
