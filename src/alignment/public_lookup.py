"""把 CrossWOZ 训练集中的机构电话和实体列表转换为可核对的摘录题。"""

from collections import defaultdict
import hashlib
import json
import re
from zipfile import ZipFile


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


def rows(raw_path):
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
