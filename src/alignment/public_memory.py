"""从 RiSAWOZ 官方训练对话的状态追踪标注构建多轮记忆和状态更新问答。"""
import hashlib
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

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


def rows(raw_path: Path):
    with ZipFile(raw_path) as archive, archive.open(TRAIN_MEMBER) as stream:
        dialogs = json.load(stream)
    for dialog in dialogs:
        yield from dialogue_rows(dialog)
