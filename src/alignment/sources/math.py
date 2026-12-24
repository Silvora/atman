"""从 Math23K 训练分区读取原题，并用精确四则运算复核上游数值答案。"""

import ast
from fractions import Fraction
import json
import operator
import re


OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
MISSING_CONTEXT = re.compile(r"如图|下图|图中|看图|如下图|下表|图表|统计图|如表|见图|看表|看下图|选项|如右|如左|"
                             r"列方程|列式|写出算式|保留.{0,3}小数|四舍五入|用分数|用百分数|几分之几|"
                             r"百分之几|示意图|填图|画图")


def equation_value(equation, *, allow_powers=False):
    """按原始字面值计算有理数。幂运算仅在明确允许时启用。"""
    if not equation.startswith("x="):
        raise ValueError("缺少 x= 标记")
    expr = equation[2:].strip().replace("[", "(").replace("]", ")")
    if len(expr) > 160 or not re.fullmatch(r"[0-9+*/(). -]+", expr):
        raise ValueError("不支持的算式")

    def calculate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expr, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -calculate(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](calculate(node.left), calculate(node.right))
        if allow_powers and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base = calculate(node.left)
            exponent = calculate(node.right)
            if exponent.denominator == 1 and 0 <= exponent <= 12 and abs(base) <= 10**6:
                return base ** int(exponent)
        raise ValueError("不支持的运算符")

    return calculate(ast.parse(expr, mode="eval").body)


def checked_row(record):
    question = record["original_text"].strip()
    answer = record["ans"].strip()
    if (not re.search(r"[\u4e00-\u9fff]", question) or MISSING_CONTEXT.search(question)
            or not NUMBER.fullmatch(answer)):
        return None
    try:
        if equation_value(record["equation"]) != Fraction(answer):
            return None
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None
    return {
        "task": "基础算术",
        "messages": [
            {"role": "user", "content": question + "\n只输出计算结果，用阿拉伯数字作答，不写单位。"},
            {"role": "assistant", "content": answer},
        ],
        "source": "math23k",
        "original_prompt": question,
        "source_ref": f"math23k_train.json#id={record['id']}",
    }


def protected_questions(root):
    """检查完整原题和仅数字不同的较长题型，供 SFT、DPO 共用。"""
    from ...pretraining.supplement import DIGITS, HAN, Guard, heldout, canonical

    prompts = list(heldout(root))
    templates = {DIGITS.sub("@", key) for p in prompts
                 if DIGITS.search(key := canonical(p)) and len(HAN.findall(key)) >= 14}
    return Guard(prompts), templates


def training_rows(root):
    from ...pretraining.supplement import DIGITS, canonical

    guard, templates = protected_questions(root)
    for row in rows(root / "data/raw/math23k_train.json"):
        key = canonical(row["original_prompt"])
        if not guard.hits(key) and DIGITS.sub("@", key) not in templates:
            yield row


def rows(raw_path):
    # 上游文件是逐条排列的、多行 JSON 对象，既不是 JSON 数组，也不是 JSONL。
    from pathlib import Path

    with Path(raw_path).open(encoding="utf-8") as stream:
        buffer = []
        for line in stream:
            if not line.strip():
                continue
            buffer.append(line)
            if line.rstrip() != "}":
                continue
            row = checked_row(json.loads("".join(buffer)))
            if row is not None:
                yield row
            buffer.clear()
        if buffer:
            raise ValueError(f"Math23K 文件末尾存在不完整的记录：{raw_path}")
