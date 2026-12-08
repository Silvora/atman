"""将 CLUENER 的实体标注和 CMRC 2018 的人工问答转换为可回查原文的专项样本。"""

import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from pathlib import Path
from zipfile import ZipFile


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


def rows(raw_path: Path):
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
