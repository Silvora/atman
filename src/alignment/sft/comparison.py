"""用独立公开记录建立多轮评测，并等量替换 M 专项训练样本。"""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from ...pretraining.data import sha256_file
from ..data import ROOT, load_sft_tokenizer
from .multitask import normalized, user_keys

RAW = ROOT / "data/raw"
BASE = ROOT / "data/processed/alignment/specialty_public.parquet"
GENERAL = BASE.with_name("general.parquet")
OUTPUT = BASE.parent.parent / "specialty_m_comparison"
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
SCHOOLS = RAW / "hk_edb_school_locations.csv"
RETAIL = RAW / "chinese_ambiguous_reference.json"
PARKS = RAW / "hk_td_park_snapshot.json"
LIBRARIES = RAW / "hkpl_computer_snapshot.json"
IDENTIFIER = "多轮编号追问"
UPDATE = "多轮 JSON 多字段修改"
MISSING = "多轮字段追问"
RETAIL_TASK = "多轮交流"
MISSING_ANSWER = "未提供"
SOURCES = (SCHOOLS, RETAIL, PARKS, LIBRARIES)


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def stable(value):
    return hashlib.sha256(value.encode()).hexdigest()


def turn(user, expected):
    return {"user": user, "expected": expected}


def make_case(source, ref, category, turns):
    ident = stable(f"{source.name}/{ref}/{category}")[:20]
    return {"id": ident, "source": source.name, "source_ref": ref, "category": category, "turns": turns}


def school_cases():
    with SCHOOLS.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ref, name, district, school_type = (row[k].strip() for k in ("SCHOOL NO.", "中文名稱", "分區", "中文類別"))
            if not ref.isdecimal() or not all((name, district, school_type)):
                continue
            tel, fax = (row[k].strip() for k in ("聯絡電話", "傳真號碼"))
            if all(re.fullmatch(r"[0-9]{8}", s) for s in (tel, fax)) and tel != fax:
                record = f"校务登记摘录｜名称 {name}｜校址编号 {ref}｜办公室电话 {tel}｜传真 {fax}"
                pairs = [("办公室电话", tel), ("传真", fax), ("校址编号", ref)]
                # 在原记录内变换目标字段和问法，覆盖三种字段恰好共存的情况。
                order = int(stable(ref)[0], 16) % len(pairs)
                first, second, third = pairs[order:] + pairs[:order]
                queries = (
                    (f"{record}\n先抄{first[0]}，只回原号码。", f"我现在要的是{second[0]}，请单独抄出。",
                     f"还少一个{third[0]}，按登记表原样填。"),
                    (f"录入这条：{record}。{first[0]}这一栏怎么填？只填值。",
                     f"再核一下{second[0]}，给我原值。", f"最后一栏是{third[0]}，仅回复内容。"),
                )[order % 2]
                yield make_case(SCHOOLS, ref, IDENTIFIER, [
                    turn(queries[0], first[1]), turn(queries[1], second[1]), turn(queries[2], third[1]),
                ])
            old = {"学校": name, "分区": "", "类别": ""}
            corrected = {"学校": name, "分区": district, "类别": ""}
            final = {**corrected, "类别": school_type}
            # 官方数据提供真实字段值，填表步骤在这里构造。
            yield make_case(SCHOOLS, ref, UPDATE, [
                turn(f"建立草稿 {dump(old)}。这次只回复学校名称。", name),
                turn(f"先补分区为「{district}」，保留其余字段，交回完整 JSON。", corrected),
                turn(f"再把类别填为「{school_type}」。把当前三栏完整交回，使用 JSON。", final),
            ])
            yield make_case(SCHOOLS, ref, MISSING, [
                turn(f"这份校务摘录只有学校「{name}」、分区「{district}」和校址编号「{ref}」。先报分区。",
                     district),
                turn("这份摘录里有办公室电话吗？有就原样抄，没有只写「未提供」。", MISSING_ANSWER),
            ])


def retail_rows():
    """保留真实的客服澄清回合和顾客原话，使用上游的对话轮次标注。"""
    for index, record in enumerate(json.loads(RETAIL.read_bytes()), 1):
        history = []
        for position, (text, label) in enumerate(zip(record["total_split"], record["split_sentence_type"]), 1):
            if str(label) not in tuple("012345678"):
                break
            role = "user" if str(label) in ("0", "3") else "assistant"
            text = re.split(r"[:：]", text, maxsplit=1)[-1].strip().strip("“”\"")
            if not text or re.search(r"https?://|<\||(?<!\d)1[3-9]\d{9}(?!\d)", text):
                break
            if not history and role == "assistant":
                continue
            if history and history[-1]["role"] == role:
                history[-1] = {"role": role, "content": f"{history[-1]['content']}\n{text}"}
            else:
                history.append({"role": role, "content": text})
            if role == "assistant" and str(label) in ("1", "4") and len(history) >= 4:
                yield {"task": RETAIL_TASK, "source": RETAIL.name, "source_ref": f"{index}:{position}",
                       "messages": list(history)}


def park_cases():
    payload = json.loads(PARKS.read_bytes())
    if payload.get("exceededTransferLimit"):
        raise ValueError("停车场来源超出单页上限，请保存完整快照")
    for entry in payload["features"]:
        row = entry["attributes"]
        name, code, district = (str(row[k] or "").strip() for k in ("name_sc", "park_id", "district_sc"))
        if not all((name, code, district)):
            continue
        ref = str(row["OBJECTID"])
        record = f"停车登记卡「{name}」｜档案序号 {ref}｜车场识别码 {code}｜所属区 {district}。"
        yield make_case(PARKS, code, IDENTIFIER, [
            turn(f"{record}入档先录车场识别码，回复只填该栏。", code),
            turn("我切换到档案序号这一格了。这里填什么？只给序号。", ref),
            turn("回到刚才那张卡，所属区是哪一个？只给区名。", district),
        ])
        yield make_case(PARKS, code, UPDATE, [
            turn(f"{record}我要校对三栏，先把区名单独回给我。", district),
            turn(f"我草稿把档案序号写成空值，请填上卡中的序号。交回键为「序号」「识别码」「所属区」的 JSON，"
                 f"三项值均用字符串。保留原识别码和区名。", {"序号": ref, "识别码": code, "所属区": district}),
            turn("展架临时改用内部别名。仅把识别码栏改成临时，其他两栏照前。交回同样的 JSON。",
                 {"序号": ref, "识别码": "临时", "所属区": district}),
        ])
        yield make_case(PARKS, code, MISSING, [
            turn(f"{record}我先核对它所在的区。只回复区名。", district),
            turn("同一张卡上的收费标准填什么？只摘卡上文字，没有该栏就写「未提供」。", MISSING_ANSWER),
        ])


def library_cases():
    for row in json.loads(LIBRARIES.read_bytes()):
        ref = row["libraryCode"]
        name = row["libraryDisplayName"]
        district = row["district"]
        groups = row.get("sessionList", [])
        groups = groups[0]["workstationGroup"] if groups else []
        if not groups:
            continue
        group = groups[0]
        gid, seats = str(group["groupId"]), group["availableWktNumber"]
        new_seats = 0 if seats else 1
        record = (f"{name}的预约快照｜分区 {district}｜馆代码 {ref}｜工作站组号 {gid}｜剩余座 {seats}。")
        yield make_case(LIBRARIES, ref, IDENTIFIER, [
            turn(f"{record}刚录工作站表，组号填哪一个？只写原值。", gid),
            turn("现在在另一张表录馆代码。同一个场馆，回代码即可。", ref),
            turn("这一批预约还有多少座？写阿拉伯数字。", str(seats)),
        ])
        yield make_case(LIBRARIES, ref, UPDATE, [
            turn(f"{record}请先给我馆代码，马上核对。", ref),
            turn("做一个 JSON 便签，键用「馆代码」「组号」「座位」。前两项是字符串，座位是整数，按快照填。",
                 {"馆代码": ref, "组号": gid, "座位": seats}),
            turn(f"演练用的便签把座位数改为 {new_seats}。照抄另外两项，还是交回原键的完整 JSON。",
                 {"馆代码": ref, "组号": gid, "座位": new_seats}),
        ])
        yield make_case(LIBRARIES, ref, MISSING, [
            turn(f"{record}先核对还有几个空座，使用数字。", str(seats)),
            turn("同一条快照记了收费金额吗？按快照写，没有记录时只答「未提供」。", MISSING_ANSWER),
        ])


def evaluation_cases():
    candidates = defaultdict(list)
    for case in (*park_cases(), *library_cases()):
        candidates[case["source"]].append(case)
    # 按场馆或停车场 ID 固定分组。每个原始实体只出现在一道题中。
    result = []
    for cases in candidates.values():
        groups = defaultdict(dict)
        for case in cases:
            groups[case["source_ref"]][case["category"]] = case
        ordered = sorted(groups, key=stable)
        for index, ref in enumerate(ordered[:90]):
            category = (IDENTIFIER, UPDATE, MISSING)[index % 3]
            result.append(groups[ref][category])
    return result


def training_rows():
    for case in school_cases():
        messages = []
        for index, item in enumerate(case["turns"], 1):
            expected = item["expected"]
            messages += [{"role": "user", "content": item["user"]},
                         {"role": "assistant", "content": expected if isinstance(expected, str) else dump(expected)}]
            # 每个目标用完整对话前缀，专项编码器只学习该行最后的助手回答。
            if index >= 2:
                yield {"task": case["category"], "source": case["source"],
                       "source_ref": f"{case['source_ref']}:{index}", "messages": list(messages)}
    yield from retail_rows()


def user_history(case):
    return tuple(normalized(item["user"]) for item in case["turns"])


def matched_history(rows, blocked):
    for row in rows:
        keys = user_keys(row["messages"])
        if any(tuple(keys[:i]) in blocked for i in range(1, len(keys) + 1)):
            raise ValueError("独立评测与训练的归一化题面重叠")


def prepare(staged):
    evaluation = evaluation_cases()
    if not evaluation or {case["source"] for case in evaluation} != {PARKS.name, LIBRARIES.name}:
        raise ValueError("两个评测来源都必须有测试用例")
    blocked = {key[:i] for key in map(user_history, evaluation) for i in range(1, len(key) + 1)}
    tokenizer, _ = load_sft_tokenizer(TOKENIZER)
    additions = []
    seen = set()
    rejected = Counter()
    for row in training_rows():
        messages = row["messages"]
        texts = [message["content"] for message in messages]
        width = 1 + sum(len(seq.ids) + 2 for seq in tokenizer.encode_batch(texts, add_special_tokens=False))
        key = tuple(user_keys(messages))
        if width > 512 or key in seen:
            reason = "long" if width > 512 else "duplicate"
            rejected[(row["source"], reason)] += 1
            continue
        seen.add(key)
        additions.append(row)
    if {row["source"] for row in additions} != {SCHOOLS.name, RETAIL.name}:
        raise ValueError("两个训练补充来源都必须有合格样本")
    matched_history(additions, blocked)

    needed = Counter(row["task"] for row in additions)
    eligible = defaultdict(list)
    old_sources = {
        IDENTIFIER: {"public_notice_records.jsonl", "cn_rail_lines.json"},
        UPDATE: {"public_notice_records.jsonl", "tableqa_train_tables.jsonl"},
        MISSING: {"risawoz_rewrite.zip"},
        RETAIL_TASK: {"minimind"},
    }
    parquet = pq.ParquetFile(BASE)
    position = 0
    for batch in parquet.iter_batches(batch_size=4096):
        rows = batch.to_pylist()
        matched_history(rows, blocked)
        for offset, row in enumerate(rows):
            task, source = row["task"], row["source"]
            if source in {PARKS.name, LIBRARIES.name}:
                raise ValueError("评测来源混入原专项数据")
            if source in old_sources.get(task, ()):
                i = position + offset
                eligible[task].append((stable(f"{source}/{row['source_ref']}/{i}"), i, source))
        position += batch.num_rows
    for batch in pq.ParquetFile(GENERAL).iter_batches(batch_size=4096, columns=["messages"]):
        matched_history(batch.to_pylist(), blocked)

    selected = {}
    removed = Counter()
    for task, count in needed.items():
        if len(eligible[task]) < count:
            raise ValueError(f"{task} 可用于等量替换的旧样本不足")
        for _, position, source in sorted(eligible[task])[:count]:
            selected[position] = task
            removed[(task, source)] += 1
    schema = parquet.schema_arrow.remove_metadata()
    position = 0
    by_task = defaultdict(list)
    for row in additions:
        by_task[row["task"]].append(row)
    new_rows = {task: iter(rows) for task, rows in by_task.items()}
    with pq.ParquetWriter(staged / "train.parquet", schema, compression="zstd") as writer:
        for batch in parquet.iter_batches(batch_size=4096):
            rows = batch.to_pylist()
            for offset in range(len(rows)):
                if position + offset in selected:
                    rows[offset] = next(new_rows[selected[position + offset]])
            position += batch.num_rows
            writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=schema))
    if any(next(rows, None) is not None for rows in new_rows.values()):
        raise ValueError("等量替换后仍有未写入的补充数据")
    (staged / "evaluation.jsonl").write_text("".join(dump(case) + "\n" for case in evaluation), encoding="utf-8")
    return {
        "source_sha256": {path.name: sha256_file(path) for path in (*SOURCES, BASE, GENERAL, TOKENIZER)},
        "output_sha256": {path.name: sha256_file(path) for path in sorted(staged.iterdir())},
        "train_rows": parquet.metadata.num_rows,
        "exact_evaluation_prompt_overlap": 0,
        "added": dict(Counter(f"{row['task']}/{row['source']}" for row in additions)),
        "replaced": {f"{task}/{source}": count for (task, source), count in removed.items()},
        "rejected": {f"{source}/{reason}": count for (source, reason), count in rejected.items()},
        "evaluation": dict(Counter(f"{case['category']}/{case['source']}" for case in evaluation)),
    }


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT) + ".lock"):
        if not OUTPUT.exists():
            with TemporaryDirectory(prefix=f".{OUTPUT.name}-", dir=OUTPUT.parent) as temporary:
                staged = Path(temporary) / "data"
                staged.mkdir()
                manifest = prepare(staged)
                (staged / "manifest.json").write_text(dump(manifest) + "\n", encoding="utf-8")
                staged.rename(OUTPUT)
        manifest = json.loads((OUTPUT / "manifest.json").read_bytes())
        for name, digest in manifest["output_sha256"].items():
            if sha256_file(OUTPUT / name) != digest:
                raise ValueError(f"对照文件校验失败：{OUTPUT / name}")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
