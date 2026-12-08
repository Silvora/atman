"""基于上游编辑操作、等义问句和中文服务对话，构建多轮改稿与礼貌改写。"""
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from .multitask_data import normalized
from .public_memory import TRAIN_MEMBER, text

SOURCES = {"fcgec_edits", "risawoz_request_revision", "lcqmc_polite", "bq_polite", "crosswoz_polite", "risawoz_polite"}
UNSUITABLE = re.compile(r"[#<>\[\]【】\t\n]|https?://|\*\*|\d{7,}|看图|如下图|下图|如图|图片中|附件|见图|身份证号|银行卡号|傻逼|他妈的|操你|加微信|加群|色情")
BROKEN_REQUEST = re.compile(r"[您你]能这个|给我们的帮|[?？!！]{2,}|你你|您您|图片上|这句日文|这个表情")
POLITE = re.compile(r"请问|请教|请帮|请您|麻烦|劳驾|谢谢|您好|能否|可否|辛苦您")
# 仅剥离边界清晰的礼貌成分，保留命题和所有实体，答案仍是语料中的原句。
PREFIX = re.compile(r"^(?:(?:您好|你好)[，,！!。\s]*)?(?:我想请问(?:一下)?|想请问(?:一下)?|请问(?:一下)?|"
                    r"麻烦(?:您|你)?(?=帮我|给我|告诉我|查|看|介绍|推荐)|(?:劳驾|烦请)(?:您|你)?|请(?=帮我|给我|告诉我|推荐|介绍))"
                    r"[，,：:、\s]*")
THANKS = re.compile(r"[，,。！!？?](?:谢谢(?:您|你|啦|了)?|多谢(?:您|你)?)[！!。～~]*$")
PRONOUN = re.compile(r"您(?=能|可|方便|知道|有|说|提|能否|那边|这里)")
GREETING = re.compile(r"^(?:你好|您好)[，,！!。\s]+")
REQUEST = re.compile(r"请问|哪|多少|什么|[吗呢？?]|帮我|给我|介绍|推荐|查询|预订")
MODAL = re.compile(r"^(?:您|你)?(?:可以|能够|能不能|可不可以|能否|可否|能)(?:麻烦您)?(帮我|给我|替我)(.{2,75}?)(?:吗|么|嘛)[？?。]?$")
MID_REQUEST = re.compile(r"(?<=[，,。！!])(?:请问(?:一下)?|麻烦(?:您|你)?(?=帮我|给我)|请(?=帮我|给我|告诉我|推荐))")
POLITE_INSTRUCTIONS = (
    "把这句话改得礼貌些，保留所问的事情。直接给出改写后的话。",
    "下面这句话要发给对方，怎样说更客气？只写可以直接发送的版本。",
    "请保持原意，把下面的请求换成更有礼貌的说法。",
    "用客气的语气重写这句话，保留原来的信息。",
)


def clean(sentence):
    return (8 <= len(sentence) <= 150 and len(re.findall(r"[\u4e00-\u9fff]", sentence)) >= 5
            and not UNSUITABLE.search(sentence))


def direct_form(sentence):
    """反向生成直述版本。每个原句只用一次，答案始终来自上游。"""
    if not clean(sentence) or BROKEN_REQUEST.search(sentence):
        return None
    stripped = PREFIX.sub("", sentence, count=1)
    stripped = MID_REQUEST.sub("", stripped, count=1)
    stripped = THANKS.sub("？" if "？" in sentence else "。", stripped)
    stripped = PRONOUN.sub("你", stripped)
    if REQUEST.search(stripped):
        stripped = GREETING.sub("", stripped)
    modal = MODAL.fullmatch(stripped)
    if modal and not re.search("[，,。！？?]", modal[2]):
        stripped = modal[1] + modal[2] + "。"
    if stripped == sentence or not clean(stripped) or stripped.startswith(("您", "你，", "，", "一下")):
        return None
    return stripped


def polite_pair(a, b):
    """从上游正对中选原意接近且第二句具有明确礼貌成分的改写，去掉变更数值和否定的情况。"""
    return (clean(a) and clean(b) and not BROKEN_REQUEST.search(a + b)
            and not POLITE.search(a) and POLITE.search(b)
            and re.findall(r"\d+", a) == re.findall(r"\d+", b)
            and re.findall(r"不|没|别", a) == re.findall(r"不|没|别", b)
            and SequenceMatcher(None, a, b).ratio() >= .76)


def pair_examples(raw, name):
    with ZipFile(raw / (name + ".zip")) as archive, archive.open(name + "/train.tsv") as stream:
        for idx, line in enumerate(stream, 1):
            fields = line.decode().strip().split("\t")
            if len(fields) != 3:
                continue
            for side in (0, 1):
                a, b = fields[side], fields[1 - side]
                if fields[2] == "1" and polite_pair(a, b):
                    yield a, b, f"train.tsv:{idx}:pair:{1-side}"
                    break
            else:
                for side, original in enumerate(fields[:2]):
                    direct = direct_form(original)
                    if direct:
                        yield direct, original, f"train.tsv:{idx}:request:{side}"


def dialogue_examples(raw, source):
    if source == "crosswoz":
        with ZipFile(raw / "crosswoz_train.zip") as archive, archive.open("train.json") as stream:
            dialogs = json.load(stream)
        for ident, dialogue in dialogs.items():
            for idx, turn in enumerate(dialogue["messages"]):
                if turn["role"] == "usr" and any(a[0] in ("Request", "Inform") for a in turn["dialog_act"]):
                    original = turn["content"].strip()
                    direct = direct_form(original)
                    if direct:
                        yield direct, original, f"{ident}:{idx}:usr"
    else:
        with ZipFile(raw / "risawoz_dst.zip") as archive, archive.open(TRAIN_MEMBER) as stream:
            dialogs = json.load(stream)
        for dialogue in dialogs:
            ident = dialogue["dialogue_idx"]
            for idx, turn in enumerate(dialogue["dialogue"]):
                original = text(turn["transcript"])
                direct = direct_form(original)
                if direct and any(a[0] in ("Request", "Inform") for a in turn["user_acts"]):
                    yield direct, original, f"{ident}:{idx}:usr"


def polite_examples(raw):
    streams = {"lcqmc_polite": pair_examples(raw, "lcqmc"), "bq_polite": pair_examples(raw, "bq_corpus"),
               "crosswoz_polite": dialogue_examples(raw, "crosswoz"), "risawoz_polite": dialogue_examples(raw, "risawoz")}
    # 每条直述请求保留一个答案；不同请求可以有相同的礼貌表达。
    seen = set()
    while streams:
        for source, stream in list(streams.items()):
            entry = next(stream, None)
            if entry is None:
                del streams[source]
                continue
            direct, polite, ref = entry
            key = normalized(direct)
            if key == normalized(polite) or key in seen:
                continue
            seen.add(key)
            index = hashlib.sha256(direct.encode()).digest()[0] % len(POLITE_INSTRUCTIONS)
            prompt = POLITE_INSTRUCTIONS[index] + "\n" + direct
            yield {"source": source, "source_ref": ref, "task": "礼貌改写", "original_prompt": direct,
                   "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": polite}]}


def corrected(sentence, op):
    """只取一种明确操作的上游参考。MOD_n 的 n 是原串消费长度，插入点位于 pos 后面。"""
    if len(op) != 1:
        return None
    kind, edits = next(iter(op.items()))
    if kind == "Switch":
        if sorted(edits) != list(range(len(sentence))):
            return None
        return "".join(sentence[p] for p in edits)
    if kind == "Delete":
        if any(not 0 <= pos < len(sentence) for pos in edits):
            return None
        omitted = set(edits)
        return "".join(ch for i, ch in enumerate(sentence) if i not in omitted)
    if kind not in ("Insert", "Modify"):
        return None
    result = sentence
    boundary = len(sentence)
    for item in sorted(edits, key=lambda edit: edit["pos"], reverse=True):
        label, pos = item["label"], item["pos"]
        if isinstance(label, list):
            label = label[0] if label else None
        if not isinstance(label, str) or not label:
            return None
        if kind == "Insert":
            start = end = pos + 1
        else:
            match = re.fullmatch(r"MOD_(\d+)(?:\+(?:DEL|INS)_\d+)?", item["tag"])
            if not match:
                return None
            start, end = pos, pos + int(match[1])
        if not 0 <= start <= end <= boundary:
            return None
        result = result[:start] + label + result[end:]
        boundary = start
    return result


def edit_advice(draft, final, kind):
    # 引用改稿前后的局部文字给出下一轮可执行的修改要求。整句超过局部范围时跳过。
    diffs = [item for item in SequenceMatcher(None, draft, final, autojunk=False).get_opcodes() if item[0] != "equal"]
    left, right = diffs[0][1], diffs[-1][2]
    after_left, after_right = diffs[0][3], diffs[-1][4]
    start = max(0, left - 3)
    end = min(len(draft), right + 3)
    fragment = draft[start:end]
    replacement = final[after_left - (left-start):after_right + (end-right)]
    if not replacement or draft.count(fragment) != 1 or len(fragment) > min(36, len(draft)*.85):
        return None
    if draft.replace(fragment, replacement, 1) != final:
        return None
    actions = {"Insert": "补上遗漏的文字", "Delete": "删去多余成分", "Switch": "调整局部语序", "Modify": "修改不合适的用词"}
    return f"建议{actions[kind]}，把“{fragment}”改成“{replacement}”。"


def revision_examples(raw):
    data = json.loads((raw / "fcgec_train_filtered.json").read_text(encoding="utf-8"))
    seen = set()
    for uid, item in data.items():
        draft = item["sentence"].strip()
        if item["error_flag"] != 1 or not clean(draft) or normalized(draft) in seen:
            continue
        for i, operation in enumerate(json.loads(item["operation"])):
            result = corrected(draft, operation)
            if not result or result == draft or not clean(result) or normalized(result) in seen:
                continue
            advice = edit_advice(draft, result, next(iter(operation)))
            if not advice:
                continue
            seen.update((normalized(draft), normalized(result)))
            messages = [{"role": "user", "content": f"看看这段草稿，先指出可以怎么修改。\n{draft}"},
                        {"role": "assistant", "content": advice},
                        {"role": "user", "content": "按刚才的建议改好，给我完整的句子。"},
                        {"role": "assistant", "content": result}]
            if int(uid[:2], 16) % 2:
                messages[0]["content"] = f"我先发来原稿，稍后再告诉你要改哪里。\n{draft}"
                messages[1]["content"] = "好的，我会根据你的下一条要求修改原稿。"
                messages[2]["content"] = advice.split("，", 1)[1] + "其余内容保留，给我改完的整句。"
            yield {"source": "fcgec_edits", "source_ref": f"{uid}:ref{i}", "task": "多轮修改",
                   "original_prompt": draft, "messages": messages}
            break


def request_revisions(raw):
    """从同一真实对话中取用户先后表达的两个槽值，将旧稿中的对应要求改成新值。"""
    with ZipFile(raw / "risawoz_dst.zip") as archive, archive.open(TRAIN_MEMBER) as stream:
        dialogs = json.load(stream)
    seen = set()
    for dialogue in dialogs:
        previous = {}
        for idx, turn in enumerate(dialogue["dialogue"]):
            utterance = text(turn["transcript"])
            for slot, label in turn["turn_label"]:
                value = text(label)
                if len(value) < 2 or value not in utterance or not clean(utterance):
                    continue
                earlier = previous.get(slot)
                previous[slot] = (idx, value, utterance)
                if not earlier:
                    continue
                begin, old, draft = earlier
                edit = (normalized(draft), slot, value)
                if (old == value or draft.count(old) != 1 or value in draft or old in value or value in old
                        or edit in seen):
                    continue
                answer = draft.replace(old, value, 1)
                seen.add(edit)
                messages = [{"role": "user", "content": "这是我准备发送的需求，先记下原话。\n" + draft},
                            {"role": "assistant", "content": "已记下，稍后可以继续修改。"},
                            {"role": "user", "content": f"我改主意了，把“{old}”换成“{value}”，其他字不变。请给我更新后的整句话。"},
                            {"role": "assistant", "content": answer}]
                ref = f"{dialogue['dialogue_idx']}:{begin}-{idx}:{slot}"
                yield {"source": "risawoz_request_revision", "source_ref": ref, "original_prompt": draft,
                       "task": "多轮修改", "messages": messages}


def rows(raw_directory):
    raw = Path(raw_directory)
    yield from request_revisions(raw)
    yield from revision_examples(raw)
    yield from polite_examples(raw)
