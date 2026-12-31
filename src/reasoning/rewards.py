"""多任务 RL 评分。只接受完整答案，错误答案没有格式奖励。"""

from fractions import Fraction
import json
import re
import unicodedata

from .sources import JSON_TASK, NUMERIC, TASKS


def response_number(text):
    text = unicodedata.normalize("NFKC", text).strip()
    if re.fullmatch(r"-?(?:[0-9]{1,24}(?:\.[0-9]{1,24})?|[0-9]{1,24}/[0-9]{1,24})", text):
        try:
            return Fraction(text)
        except ZeroDivisionError:
            pass
    return None


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("重复 JSON 字段")
    return result


def matches(task, text, gold):
    text = text.strip()
    if task in NUMERIC:
        return response_number(text) == Fraction(gold)
    if task == JSON_TASK:
        try:
            # 顺序无关的对象，顺序敏感的字符串数组。拒绝重复键、增删字段和尾随文本。
            return json.loads(text, object_pairs_hook=unique_fields) == json.loads(gold)
        except (ValueError, RecursionError):
            return False
    if task not in TASKS:
        raise ValueError(f"未知的 RL 任务 {task}")
    return text == gold


def score(completion, tokenizer, expected):
    tokens, stopped = completion
    text = tokenizer.decode(tokens[:-1] if stopped else tokens, skip_special_tokens=False)
    task, gold = expected
    correct = matches(task, text, gold)
    return float(correct and stopped), correct, stopped
