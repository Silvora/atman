"""从公开训练表格、实体标注、目录记录和原对话中取可复核的短回答。"""
from collections import defaultdict
import csv
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re
from zipfile import ZipFile

from .public_memory import PHONE

ORDER = "顺序读取"
DISTINGUISH = "信息更新与实体辨别"
NUMBER = "号码提取"
RECALL = "多轮记忆"
HAN = re.compile(r"[\u3400-\u9fff]")
SOURCES = {"cn_statistical_streets", "cn_rail_lines", "msra_train", "tableqa_train", "crosswoz_recall"}
LABEL = {"PER": "人名", "ORG": "机构名", "LOC": "地名"}


def pick(key):
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def row(task, source, ref, prompt, answer, *, history=(), original=None):
    return {"task": task, "source": source, "source_ref": ref,
            "original_prompt": original or prompt,
            "messages": [*history, {"role": "user", "content": prompt},
                         {"role": "assistant", "content": answer}]}


def ordinal(values, selector):
    number = selector // 2 % len(values) + 1
    if selector % 2:
        return f"倒数第{number}", values[-number]
    return f"第{number}", values[number - 1]


def street_codes(path):
    # 每个行政区划记录有一个独立代码。相邻同县记录可以互作干扰项。
    with path.open(encoding="utf-8-sig", newline="") as source:
        records = (r for r in csv.DictReader(source) if r["name"].strip() and r["code"].isdigit())
        for first, second in zip_longest(records, records):
            if second and first["areaCode"] == second["areaCode"] and first["name"] != second["name"]:
                options = first, second
                ref = first["code"] + "|" + second["code"]
                preferred = pick(ref) % 2
                for idx, chosen in enumerate(options):
                    prompt = (f"区划资料摘录\n{first['name']}　{first['code']}\n{second['name']}　{second['code']}\n"
                              f"请抄录{chosen['name']}的统计用区划代码，只写数字。")
                    reference = ref if idx == preferred else ref + "#" + chosen["code"]
                    yield row(NUMBER, "cn_statistical_streets", reference, prompt, chosen["code"])
                continue
            for entry in (first, second):
                if entry is not None:
                    prompt = (f"区划资料：{entry['name']}，所属县级区划码 {entry['areaCode']}，"
                              f"统计用区划代码 {entry['code']}。请抄录统计用区划代码，只写数字。")
                    yield row(NUMBER, "cn_statistical_streets", entry["code"], prompt, entry["code"])


def rail_codes(path):
    lines = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    for line, stations in lines.items():
        for i, s in enumerate(stations):
            if len(s) < 7:
                continue
            _, name, pinyin, telegram, tm, _, province, *_ = s
            # 上游三字母电报码带有显示用的连字符，五位 TMIS 码与拼音码为另外两列。
            telegram = telegram.removeprefix("-")
            if (name, tm) in seen or not (re.fullmatch("[A-Z]{3}", telegram) and re.fullmatch("[0-9]{5}", tm)):
                continue
            seen.add((name, tm))
            selector = pick(name + tm)
            field, answer = [("电报码", telegram), ("TMIS码", tm)][selector % 2]
            prompt = (f"{line}车站登记：站名{name}，所属省区{province}，拼音码{pinyin}，"
                      f"电报码{telegram}，TMIS码{tm}。\n将{field}原样填入，只写代码。")
            yield row(NUMBER, "cn_rail_lines", f"{line}:{i}", prompt, answer)


def spans(tagged):
    entities, words = [], []
    kind = None
    for token, tag in [*tagged, ("", "O")]:
        if tag.startswith("I-") and kind == tag[2:]:
            words.append(token)
            continue
        if words:
            entities.append((kind, "".join(words)))
        kind, words = None, []
        if tag.startswith("B-") and tag[2:] in LABEL:
            kind, words = tag[2:], [token]
        elif tag != "O":
            return []  # 非法 BIO 序列整句跳过
    return entities


def ner_tasks(path):
    # 一句只分配给一个任务，实体名及出现位置来自字符级 BIO 标注。
    seen = set()
    for i, sentence in enumerate(path.read_text(encoding="utf-8-sig").strip().split("\n\n"), 1):
        tagged = [line.split() for line in sentence.splitlines()]
        if not all(len(t) == 2 for t in tagged):
            continue
        text = "".join(w for w, _ in tagged)
        if text in seen or not 12 <= len(text) <= 220:
            continue
        seen.add(text)
        entities = [(k, v) for k, v in spans(tagged) if 2 <= len(v) <= 20]
        groups = defaultdict(list)
        for k,v in entities:
            if v not in groups[k]:
                groups[k].append(v)
        key = pick(text)
        choices = [(k,vs) for k,vs in groups.items() if len(vs) >= 3]
        if choices and any(len(vs) >= 3 and all(text.count(v) == 1 for v in vs) for _,vs in choices):
            # 实体出现多次或被长度过滤会造成“第几个”的歧义。仅使用完整、唯一的类别。
            all_entities = spans(tagged)
            eligible = [(k,vs) for k,vs in choices if [v for t,v in all_entities if t == k] == vs
                        and all(text.count(v) == 1 for v in vs)]
            if eligible:
                k, names = eligible[key % len(eligible)]
                position, answer = ordinal(names, key)
                prompt = f"原文：{text}\n按出现顺序，{position}个{LABEL[k]}是什么？只摘录该名称。"
                yield row(ORDER, "msra_train", str(i), prompt, answer, original=text)
                continue
        if len(groups) < 2:
            continue
        first, second = sorted(groups)[:2]
        names = [groups[first][key % len(groups[first])], groups[second][key % len(groups[second])]]
        if any(v in u for v, u in ((names[0],names[1]), (names[1],names[0]))):
            continue
        j = key // 7 % 2
        requested = LABEL[(first,second)[j]]
        answer = names[j]
        if key // 17 % 2:
            names.reverse()
        prompt = f"材料：{text}\n「{names[0]}」和「{names[1]}」，哪一个在这段话中是{requested}？只写名称。"
        yield row(DISTINGUISH, "msra_train", str(i), prompt, answer, original=text)


def clean(value):
    if value is None:
        return ""
    s = str(value).strip()
    if not 1 <= len(s) <= 36 or s in {"None", "null", "-", "—", "--", "无", "未知"} or any(c in s for c in "\n\r|"):
        return ""
    return s


def table_tasks(tables_path, questions_path):
    # 一个查询语义只取一道原题，移除上游同一 SQL 的多种同义写法。
    questions = defaultdict(list)
    for i, line in enumerate(questions_path.read_text(encoding="utf-8").splitlines(), 1):
        record = json.loads(line)
        sql = record["sql"]
        if sql["agg"] == [0] and len(sql["sel"]) == 1 and len(sql["conds"]) == 1 and sql["conds"][0][1] == 2:
            questions[record["table_id"]].append((i, record["question"], sql["sel"][0], sql["conds"][0]))
    used_lists, used_queries = set(), set()
    with tables_path.open(encoding="utf-8") as stream:
        for line in stream:
            table = json.loads(line)
            header, values, ident = table["header"], table["rows"], table["id"]
            for qid, question, col, (where, _, value) in questions.get(ident, []):
                if col == where or not clean(value) or not HAN.search(str(value)):
                    continue
                key = (ident, col, where, str(value))
                if key in used_queries or not all(len(r) == len(header) for r in values):
                    continue
                matches = [r for r in values if str(r[where]).strip() == str(value).strip()]
                if len(matches) != 1 or not clean(matches[0][col]):
                    continue
                answer = clean(matches[0][col])
                variants = [r for r in values if clean(r[where]) and str(r[where]).strip() != str(value).strip()
                            and clean(r[col]) and clean(r[col]) != answer]
                if len(variants) < 2 or answer in question or str(value).strip() not in question:
                    continue
                index = pick(question)
                candidates = [variants[index % len(variants)], variants[(index + 1) % len(variants)]]
                candidates.insert(index % 3, matches[0])
                if len({clean(r[where]) for r in candidates}) != 3:
                    continue
                snippet = "\n".join([f"{header[where]} | {header[col]}"]
                                    + [f"{clean(r[where])} | {clean(r[col])}" for r in candidates])
                prompt = f"表格摘录（按表中记录作答）：\n{snippet}\n{question}\n只抄表中的对应值。"
                used_queries.add(key)
                yield row(DISTINGUISH, "tableqa_train", f"question:{qid}", prompt, answer, original=question)
            # 行按上游顺序。各段取不重叠的4–6行；顺序题相同的值序列只使用一次。
            width = 4 + pick(ident) % 3
            for start in range(0, len(values) - 2, width):
                block = values[start:start + width]
                if any(len(r) != len(header) for r in block):
                    continue
                eligible = []
                for col, col_name in enumerate(header):
                    names = tuple(clean(r[col]) for r in block)
                    if (clean(col_name) and len(set(names)) == len(names) and all(n and HAN.search(n) for n in names)
                            and names not in used_lists):
                        eligible.append((col, names))
                if not eligible:
                    continue
                idx = pick(f"{ident}/{start}")
                col, names = eligible[idx % len(eligible)]
                used_lists.add(names)
                position, answer = ordinal(names, idx)
                prompt = f"表中「{header[col]}」这一列依次为：\n" + "\n".join(names) + f"\n{position}项是什么？只抄这一项。"
                yield row(ORDER, "tableqa_train", f"{ident}:row={start}:column={col}", prompt, answer)


def recall_rows(path):
    with ZipFile(path) as archive, archive.open("train.json") as stream:
        dialogues = json.load(stream)
    for ident, dialogue in dialogues.items():
        messages = dialogue["messages"]
        seen_facts = set()
        for end in range(3, len(messages), 2):
            history = messages[max(0,end-5):end+1]
            if any(m["role"] != ("usr","sys")[i % 2] or PHONE.search(m["content"])
                   for i,m in enumerate(history)):
                continue
            candidates = defaultdict(set)
            for turn in history[:-2]:
                if turn["role"] == "sys":
                    for intent, domain, slot, value in turn["dialog_act"]:
                        if (intent in ("Recommend","Inform") and slot == "名称" and value in turn["content"]
                                and 2 <= len(value) <= 24):
                            candidates[domain].add(value)
            for domain, names in candidates.items():
                if len(names) != 1:
                    continue
                answer, = names
                if (domain, answer) in seen_facts:
                    continue
                if any(answer in m["content"] for m in history[-2:]):
                    continue
                # 保留前面答复中有且仅有一个该领域的实体；最后一轮不含答案。
                if any(slot == "名称" and dom == domain and v != answer for m in history[-2:]
                       for _, dom, slot, v in m["dialog_act"]):
                    continue
                transcript = [{"role": ("user","assistant")[j % 2], "content": m["content"]} for j,m in enumerate(history)]
                question = f"回看你前面的答复，你当时提到的{domain}名称是什么？只写名称。"
                seen_facts.add((domain, answer))
                yield row(RECALL, "crosswoz_recall", f"{ident}:{end}:{domain}", question, answer, history=transcript)


def rows(raw: Path):
    # 各来源迭代到结尾；同一来源内的顺序与原文件一致。
    sources = (street_codes(raw/"cn_statistical_streets.csv"), rail_codes(raw/"cn_rail_lines.json"),
               ner_tasks(raw/"msra_ner_bio_train.txt"),
               table_tasks(raw/"tableqa_train_tables.jsonl", raw/"tableqa_train_questions.jsonl"),
               recall_rows(raw/"crosswoz_train.zip"))
    for items in zip_longest(*sources):
        yield from (item for item in items if item is not None)
