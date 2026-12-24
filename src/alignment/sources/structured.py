"""从公开语料的表格、阅读标注和对话状态提取可核验的样本。"""

import csv
import hashlib
import json
import random
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile


# 公开表格、实体与多轮检索

ORDER = "顺序读取"
DISTINGUISH = "信息更新与实体辨别"
NUMBER = "号码提取"
RECALL = "多轮记忆"
HAN = re.compile(r"[\u3400-\u9fff]")
SOURCES = {"cn_statistical_streets", "cn_rail_lines", "msra_train", "tableqa_train", "crosswoz_recall"}
LABEL = {"PER": "人名", "ORG": "机构名", "LOC": "地名"}


def pick(key):
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def record_bucket(group):
    """同一公开记录的变体始终使用同一个桶，保持原划分不变。"""
    return pick("alignment-m/" + group) % 100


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
            if record_bucket("rail:" + tm) < 30:
                continue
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
            if record_bucket("tableqa:" + ident) < 30:
                continue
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


def structured_rows(raw: Path):
    # 各来源迭代到结尾；同一来源内的顺序与原文件一致。
    sources = (street_codes(raw/"cn_statistical_streets.csv"), rail_codes(raw/"cn_rail_lines.json"),
               ner_tasks(raw/"msra_ner_bio_train.txt"),
               table_tasks(raw/"tableqa_train_tables.jsonl", raw/"tableqa_train_questions.jsonl"),
               recall_rows(raw/"crosswoz_train.zip"))
    for items in zip_longest(*sources):
        yield from (item for item in items if item is not None)


# 实体抽取与阅读理解

ENTITY_LABELS = {
    "address": "地名", "book": "书名", "company": "公司名", "game": "游戏名",
    "government": "政府机构名", "movie": "影视作品名", "name": "人名",
    "organization": "组织名", "position": "职务", "scene": "景点名",
}
JSON_TASK = "JSON结构化"
FIELD_TASK = "字段提取"
SENTENCE_END = re.compile(r"[。！？；\n]+[”’」』]*")


def _row(task, source, ref, prompt, answer, original_prompt):
    return {"task": task, "source": source, "source_ref": ref, "original_prompt": original_prompt, "messages": [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": answer},
    ]}


def _entities(text, labels):
    """CLUENER 用闭区间标注。按首次位置整理，过滤边界残缺的实体类别。"""
    groups = {}
    for kind, spans_by_name in sorted(labels.items()):
        if kind not in ENTITY_LABELS:
            continue
        ordered = []
        for name, spans in spans_by_name.items():
            if (not name or name != name.strip() or not spans
                    or not any(ch.isalnum() for ch in name)
                    or any(name.count(l) != name.count(r) for l, r in (("《", "》"), ("（", "）"), ("(", ")")))
                    or not all(0 <= a <= b < len(text) and text[a:b + 1] == name for a, b in spans)):
                break
            ordered.append((min(a for a, _ in spans), name))
        else:
            if ordered:
                groups[ENTITY_LABELS[kind]] = [name for _, name in sorted(ordered)]
    return groups


def entity_rows(raw_path: Path):
    """仅打开官方压缩包中的训练集。每条原文生成一条任务，分隔 JSON 与纯文本抽取。"""
    seen = set()
    with ZipFile(raw_path) as archive, archive.open("train.json") as records:
        for line_no, line in enumerate(records, 1):
            record = json.loads(line)
            text = record["text"]
            if text in seen:
                continue
            seen.add(text)
            groups = _entities(text, record["label"])
            if not groups:
                continue
            # 由原文选择格式、字段；重新构建时保留相同任务划分。
            digest = hashlib.sha256(text.encode()).digest()
            fields = list(groups)
            field = fields[digest[1] % len(fields)]
            values = groups[field]
            ref = f"train.json:{line_no}"
            if digest[0] < 28:
                first = "最先出现的" if len(values) > 1 else ""
                prompt = f"从这段话中摘录{first}{field}，只写原文中的名称。\n{text}"
                yield _row(FIELD_TASK, "cluener2020", ref, prompt, values[0], text)
                continue

            mode = digest[2] % 4
            if mode == 0:
                prompt = f"提取下文出现的{field}。只输出 JSON 字符串数组，按原文顺序列出并去重。\n{text}"
                result = values
            elif mode == 1:
                names = "、".join(f"「{key}」" for key in fields)
                prompt = f"将原文中的{names}整理为 JSON 对象。使用这些字段名，每个值都是按出现顺序去重的字符串数组。\n{text}"
                result = groups
            elif mode == 2:
                prompt = (f"从材料提取{field}，只返回 JSON 对象。「名称」是按原文顺序去重的数组，"
                          f"「数量」是其中不同名称的个数，用整数表示。\n{text}")
                result = {"名称": values, "数量": len(values)}
            else:
                # 同时构造真、假两类可验证标记。布尔字段的含义在请求中明示。
                if digest[3] % 2:
                    key, flag, rule = "有多个", len(values) > 1, "不同名称超过一个"
                else:
                    key, flag, rule = "仅一个", len(values) == 1, "恰有一个不同名称"
                prompt = (f"请把文中的{field}写成 JSON 对象。「名称」用数组按出现顺序去重，"
                          f"「{key}」用布尔值，{rule}时为 true，其余为 false。\n{text}")
                result = {"名称": values, key: flag}
            answer = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
            yield _row(JSON_TASK, "cluener2020", ref, prompt, answer, text)


def _excerpt(text, start, stop, limit=275):
    """取包含整个答案的连续原文。尽量保留答案所在句和两侧句子，避开句中截断。"""
    if len(text) <= limit:
        return text
    bounds = [0, *(m.end() for m in SENTENCE_END.finditer(text)), len(text)]
    left = bisect_right(bounds, start) - 1
    right = bisect_left(bounds, stop)
    if bounds[right] - bounds[left] > limit:
        return None
    # 优先扩展当前较短的一侧。只能扩展另一侧时，利用剩余篇幅保留上下文。
    while True:
        prev_ok = left > 0 and bounds[right] - bounds[left - 1] <= limit
        next_ok = right + 1 < len(bounds) and bounds[right + 1] - bounds[left] <= limit
        if prev_ok and (not next_ok or start - bounds[left] <= bounds[right] - stop):
            left -= 1
        elif next_ok:
            right += 1
        else:
            return text[bounds[left]:bounds[right]]


def cmrc_rows(raw_path: Path):
    """使用固定的 CMRC 2018 官方训练文件。保留人工提问，原文定位不符时跳过。"""
    with Path(raw_path).open(encoding="utf-8") as file:
        articles = json.load(file)["data"]
    seen = set()
    for article in articles:
        for para in article["paragraphs"]:
            context = para["context"]
            # 同一段的人工问答只分配到同一任务，避免两个任务来回复用相同材料。
            structured = hashlib.sha256(context.encode()).digest()[0] < 17
            for qa in para["qas"]:
                question = qa["question"].strip()
                candidates = {item["text"] for item in qa["answers"]}
                if not question or len(candidates) != 1:
                    continue
                answer = candidates.pop()
                if not (1 <= len(answer) <= 64 and answer == answer.strip() and any(c.isalnum() for c in answer)):
                    continue
                start = qa["answers"][0]["answer_start"]
                stop = start + len(answer)
                if start < 0 or context[start:stop] != answer:
                    continue
                excerpt = _excerpt(context, start, stop)
                if not excerpt or (question, excerpt) in seen:
                    continue
                seen.add((question, excerpt))
                if structured:
                    prompt = f"材料：{excerpt}\n问题：{question}\n用 JSON 对象回答，字段「答案」填写从原文摘录的字符串。"
                    reply = json.dumps({"答案": answer}, ensure_ascii=False, separators=(",", ":"))
                    yield _row(JSON_TASK, "cmrc2018", qa["id"], prompt, reply, question)
                else:
                    prompt = f"材料：{excerpt}\n问题：{question}\n请只摘录原文中的答案。"
                    yield _row(FIELD_TASK, "cmrc2018", qa["id"], prompt, answer, question)


# 基于 CrossWOZ 的信息查询

DOMAINS = {"餐馆", "景点", "酒店"}
LIST_SLOTS = {"推荐菜", "周边景点", "周边餐馆", "周边酒店", "名称"}
LANDLINE = re.compile(r"010[ -]?[1-9][0-9]{7}")
OTHER_NUMBER = re.compile(r"[0-9][0-9() -]{5,}[0-9]")
SEPARATOR = re.compile(r"\s*(?:[、,，;；]\s*)?(?:和|以及|还有|或者|或|及|与)?\s*")
FALLBACK = re.compile(r"不知道|无法提供|暂时没有|暂无|不详|没有找到|没有查到|未查到|查不到|抱歉|对不起")


def lookup(text, acts):
    """返回任务、指令、答案、去重键；每条服务回复最多产生一道题。"""
    if FALLBACK.search(text):
        return None
    fields = defaultdict(set)
    for intent, domain, slot, value in acts:
        if intent in {"Inform", "Recommend"} and domain in DOMAINS and value:
            fields[domain, slot].add(value)

    phones = {v for (_, slot), values in fields.items() if slot == "电话" for v in values}
    if len(phones) == 1:
        phone = next(iter(phones))
        if LANDLINE.fullmatch(phone) and OTHER_NUMBER.findall(text) == [phone]:
            # 保留原始号码的连字符；训练的是从给定材料摘录，并非提供实时联系方式。
            return ("号码提取", f"材料：{text}\n请从材料中提取机构的联系电话，只输出原文中的号码。",
                    phone, text)

    for (_, slot), values in fields.items():
        if slot not in LIST_SLOTS or len(values) < 3 or any(text.count(v) != 1 for v in values):
            continue
        ordered = sorted(values, key=text.index)
        if any(len(v) < 2 for v in ordered):
            continue
        positions = [text.index(v) for v in ordered]
        # 摘录必须是一段连续列举。漏标的夹项、实体重叠、插入解释等均不收录。
        if not all(p + len(v) < q and SEPARATOR.fullmatch(text[p + len(v):q])
                   for p, v, q in zip(positions, ordered, positions[1:])):
            continue
        snippet = text[positions[0]:positions[-1] + len(ordered[-1])]
        choice = int.from_bytes(hashlib.sha256(snippet.encode()).digest()[:4], "big")
        number = (choice // 2) % len(ordered) + 1
        reverse = bool(choice % 2)
        answer = ordered[-number] if reverse else ordered[number - 1]
        direction = "倒数第" if reverse else "第"
        question = f"名单摘录：{snippet}\n按上面的排列顺序，{direction}{number}项是什么？只输出该项原文。"
        return "顺序读取", question, answer, tuple(ordered)
    return None


def lookup_rows(raw_path):
    with ZipFile(raw_path) as archive, archive.open("train.json") as stream:
        dataset = json.load(stream)
    used_texts = set()
    used_lists = set()
    for dialog_id, dialog in dataset.items():
        for i, message in enumerate(dialog["messages"]):
            text = message["content"].strip()
            if message["role"] != "sys" or text in used_texts:
                continue
            example = lookup(text, message["dialog_act"])
            if example is None:
                continue
            task, question, answer, key = example
            if task == "顺序读取":
                if key in used_lists:
                    continue
                used_lists.add(key)
            used_texts.add(text)
            yield {"task": task, "source": "crosswoz_lookup", "source_ref": f"{dialog_id}:{i}",
                   "messages": [{"role": "user", "content": question},
                                {"role": "assistant", "content": answer}]}


# 多轮状态记忆与更新

TRAIN_MEMBER = "task2-data-DST/dst_all_train10000.json"
SOURCE = "risawoz"
MEMORY = "多轮记忆"
UPDATE = "信息更新与实体辨别"
# 原数据为分词文本；保留英文词之间的空格，拼回中文原句。
CJK_SPACE = re.compile(r"(?<![A-Za-z0-9])\s+|\s+(?![A-Za-z0-9])")
PHONE = re.compile(r"(?<!\d)(?:1[3-9]\d[-－ ]?\d{4}[-－ ]?\d{4}|0\d{2,3}[-－]?\d{7,8})(?!\d)")
TEMPLATES = (
    "回顾刚才的对话，我对{domain}最后提到的{slot}是什么？只写对应的值。",
    "请根据我前面说的话，只回答{domain}的{slot}，以我最后提到的为准。",
    "刚才聊{domain}时，我最后说的{slot}是什么？请直接给出原值。",
)


def text(value):
    return CJK_SPACE.sub("", value.strip())


def belief(turn):
    return {key: text(value)
            for entry in turn["belief_state"] if entry["act"] == "inform"
            for key, value in entry["slots"]}


def dialogue_rows(dialog):
    ident = dialog["dialogue_idx"]
    rng = random.Random(hashlib.sha256(ident.encode()).digest())
    turns = dialog["dialogue"]
    states = [belief(turn) for turn in turns]
    candidates = {MEMORY: [], UPDATE: []}
    history = []
    mentions = {}
    for i, turn in enumerate(turns[:-1]):
        utterance = text(turn["transcript"])
        # DST 中的 system_transcript 是对上一条用户消息的回复。
        reply = text(turns[i + 1]["system_transcript"])
        if not reply or not utterance:
            break
        history.extend(({"role": "user", "content": utterance},
                        {"role": "assistant", "content": reply}))
        for key, raw_value in turn["turn_label"]:
            value = text(raw_value)
            if states[i].get(key) == value and value in utterance and 2 <= len(value) <= 24:
                mentions.setdefault(key, []).append((i, value))

        # 提问前至少两轮真实问答。只使用保留上下文中明确提过的用户状态。
        first = max(0, i - 4)
        context = history[2 * first:]
        if i == 0 or any(PHONE.search(m["content"]) for m in context):
            continue
        for key, known in mentions.items():
            index, answer = known[-1]
            if index < first or states[i].get(key) != answer:
                continue
            changed = any(old != answer and j >= first for j, old in known[:-1])
            # 单纯记忆必须回看更早的一轮；有更新时要求旧值、新值均可回查。
            if not changed and (i == index or answer in utterance or answer in reply):
                continue
            domain, slot = key.split("-", 1)
            if answer in {"随便", "不限", "不在意", "不知道", "无所谓", "dontcare"}:
                continue
            prompt = rng.choice(TEMPLATES).format(domain=domain, slot=slot)
            if answer in prompt:
                continue
            task = UPDATE if changed else MEMORY
            # 同一个事实等到不同轮次再问仍是同一标注；新槽位或实际改值才形成独立目标。
            last_change = next((j for j, value in reversed(known) if value != answer), -1)
            fact = (key, last_change, answer)
            candidates[task].append((fact, {
                "task": task,
                "messages": context + [{"role": "user", "content": prompt},
                                       {"role": "assistant", "content": answer}],
                "source": SOURCE,
                "source_ref": f"{ident}|turns={first}-{i}|slot={key}",
            }))
    # 全部独立标注均可入选。对同一标注有多份窗口时优先沿用已发布版本的窗口。
    for options in candidates.values():
        if options:
            preferred = rng.choice(options)
            seen = set()
            for fact, record in [preferred, *options]:
                if fact not in seen:
                    seen.add(fact)
                    yield record


def memory_rows(raw_path: Path):
    with ZipFile(raw_path) as archive, archive.open(TRAIN_MEMBER) as stream:
        dialogs = json.load(stream)
    for dialog in dialogs:
        yield from dialogue_rows(dialog)
