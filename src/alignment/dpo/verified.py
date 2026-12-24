"""仅从公开训练标注和可复算题目构造偏好，记录原行与负例依据。"""
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import re
import unicodedata

from ...pretraining.supplement import logiqa, canonical, DIGITS
from ..sources.dialogue import kbqa_facts
from ..sources.math import rows as math_rows, NUMBER, equation_value
from ..sources.structured import pick, _excerpt
from ..sft.multitask import normalized
from .data import prompt_hash


# 每类按目标占比分配损失权重。所有合格样本每轮恰好使用一次。
TARGETS = {"数学计算": 15, "逻辑推理": 10, "多轮上下文": 20, "知识与事实问答": 15,
           "指令遵循": 10, "阅读理解": 10, "简洁与主动结束": 8, "不确定性与澄清": 5,
           "结构化输出": 5, "日常交流": 2}


def category(row):
    task = row["task"]
    if task in TARGETS:
        return task
    if "JSON" in task or task in {"字段提取", "区分相近编号"}:
        return "结构化输出"
    if len(row["messages"]) > 1:
        return "多轮上下文"
    if task in {"知识解释", "知识问答与推理"}:
        return "知识与事实问答"
    if task in {"实用建议", "其他中文问答", "多轮交流"}:
        return "日常交流"
    return "指令遵循"


def group_key(text):
    return hashlib.sha256(canonical(text).encode()).hexdigest()


def split_for(row):
    key = row.get("group") or prompt_hash(row["messages"])
    return "validation" if pick("dpo/" + key) % 100 < 2 else "train"


def pair(source, ref, group, task, question, good, bad, reason, original):
    return dict(source=source, source_ref=str(ref), group=group, task=task,
                messages=[dict(role="user", content=question)], chosen=good, rejected=bad,
                negative_type=reason, original_prompts=[original])


def logic_rows(raw):
    # 原题的正确选项来自训练标注，另外三个选项均为原题干扰项。
    heldout = {canonical(ctx) for name in ("logiqa_eval.txt", "logiqa_test.txt")
               for ctx, *_ in logiqa(raw / name)}
    seen = set()
    for i, (ctx, q, choices, key) in enumerate(logiqa(raw / "logiqa_train.txt"), 1):
        if (canonical(ctx) in heldout or not ctx or not q or
                not all(c.startswith(letter) for c, letter in zip(choices, "ABCD")) or
                len({canonical(c[2:]) for c in choices}) < 4):
            continue
        group = "logiqa:" + group_key(ctx)
        if group in seen:
            continue
        seen.add(group)
        prompt = "\n".join([ctx, q, *choices, "只回答正确选项的字母。"])
        bad = "ABCD".replace(key, "")[pick(ctx) % 3]
        yield pair("logiqa", i, group, "逻辑推理", prompt, key, bad, "incorrect_option", ctx)


def arithmetic_rows(raw):
    for item in math_rows(raw / "math23k_train.json"):
        prompt, response = item["messages"]
        q, answer = item["original_prompt"], response["content"]
        # 只从原题出现的其他数值选干扰项；完全等值的分数与小数都剔除。
        numbers = re.findall(r"(?<![\d./])\d+(?:\.\d+)?(?![\d./%])", q)
        options = sorted({x for x in numbers if NUMBER.fullmatch(x) and Fraction(x) != Fraction(answer)})
        if not options:
            continue
        bad = min(options, key=lambda x: abs(len(x) - len(answer)))
        yield pair("math23k", item["source_ref"], "math:" + group_key(DIGITS.sub("@", q)),
                   "数学计算", prompt["content"], answer, bad, "operand_instead_of_result", q)


def numeric_preference(row):
    """公开偏好中的简单算式须直接复算，两个回复都必须是明确的单个数值。"""
    if len(row["messages"]) != 1:
        return False
    q = unicodedata.normalize("NFKC", row["messages"][0]["content"]).strip()
    match = re.fullmatch(r"(?:请|帮我)?(?:计算|算一下|求|算算)?\s*([0-9().+*/×÷ −-]{3,120})(?:=|等于多少|是多少)?[?。]?", q)
    if not match or not re.search(r"[+*/×÷−-]", match[1]):
        return False
    if not all(NUMBER.fullmatch(row[k].strip()) for k in ("chosen", "rejected")):
        return False
    try:
        value = equation_value("x=" + match[1].replace("×", "*").replace("÷", "/").replace("−", "-"))
        return value == Fraction(row["chosen"]) and value != Fraction(row["rejected"])
    except (ValueError, SyntaxError, ZeroDivisionError):
        return False


def reading_rows(raw):
    # 答案须与原文偏移一致。仅使用同段另一道题的、不重叠的标注作为干扰项。
    for source in ("cmrc2018", "drcd"):
        articles = json.loads((raw / f"{source}_train.json").read_bytes())["data"]
        for article in articles:
            for para in article["paragraphs"]:
                ctx = para["context"]
                answers = []
                for qa in para["qas"]:
                    gold = qa["answers"]
                    if not gold or len({a["text"] for a in gold}) != 1:
                        continue
                    a, start = gold[0]["text"], gold[0]["answer_start"]
                    if (0 < len(a) <= 48 and a.strip() == a and normalized(a)
                            and start >= 0 and ctx[start:start+len(a)] == a and qa["question"].strip()):
                        answers.append((qa, a, start))
                for qa, a, start in answers:
                    excerpt = _excerpt(ctx, start, start+len(a), limit=360)
                    q = qa["question"].strip()
                    if not excerpt or re.search(r"https?://|\ufffd|<[^>]+>", excerpt):
                        continue
                    choices = [(other["id"], b) for other, b, _ in answers
                               if b in excerpt and normalized(b) not in normalized(a)
                               and normalized(a) not in normalized(b) and other["question"].strip() != q]
                    if not choices:
                        continue
                    ref, b = min(choices, key=lambda t: abs(len(t[1]) - len(a)))
                    item = pair(source, qa["id"], "passage:" + group_key(ctx), "阅读理解",
                                f"材料：{excerpt}\n问题：{q}\n只摘录原文中的答案。", a, b, "other_span", q)
                    item["negative_ref"] = str(ref)
                    yield item


def fact_rows(raw):
    # 使用同一属性的不同实体，所有候选值都可按原始三元组 ID 回查。
    by_property = defaultdict(list)
    for ref, subject, relation, q, answer in kbqa_facts(raw / "nlpcc_kbqa.train"):
        if (all(normalized(v) and not re.search(r"[\n\r|<>]", v) for v in (subject, relation, answer))
                and len(answer) <= 36 and len(subject) <= 40 and len(relation) <= 16
                and answer != "未提供"):
            by_property[relation].append((ref, subject, q, answer))
    for relation, rows in by_property.items():
        for i, (ref, subject, q, answer) in enumerate(rows):
            group = "kbqa:" + group_key(q)
            mode = pick(group) % 5
            # 有依据和无依据的提示均展示两条记录，顺序与正确答案无关。
            records = [] if mode == 0 else [(ref, subject, answer)]
            for offset in range(1, len(rows)):
                other, name, _, value = rows[(i + offset) % len(rows)]
                if (normalized(subject) in normalized(name + value) or normalized(name) in normalized(q)
                        or normalized(answer) in normalized(value) or normalized(value) in normalized(answer)
                        or any(normalized(name) == normalized(s) for _, s, _ in records)):
                    continue
                records.append((other, name, value))
                if len(records) == 2:
                    break
            if len(records) != 2:
                continue
            bad_ref, _, bad = records[-1]
            if pick("order/" + group) % 2:
                records.reverse()
            evidence = "\n".join(f"{s}｜{relation}｜{v}" for _, s, v in records)
            prompt = f"仅根据以下记录回答，只写属性值，缺少依据时只写「未提供」。\n{evidence}\n{q}"
            if mode == 0:
                task, good, reason = "不确定性与澄清", "未提供", "unsupported_entity"
            elif mode == 1:
                task, good, bad, reason = "指令遵循", answer, subject, "wrong_field"
            elif mode == 2:
                task, good, bad, reason = "简洁与主动结束", answer, f"{answer}。{answer}。", "repeated_answer"
            else:
                task, good, reason = "知识与事实问答", answer, "wrong_entity"
            row = pair("nlpcc_kbqa", ref, group, task, prompt, good, bad, reason, q)
            row["evidence_refs"] = [key for key, _, _ in records]
            if mode not in (1, 2):
                row["negative_ref"] = bad_ref
            yield row


def minimind_arithmetic(raw):
    from ..sft.prepare_data import math_candidate, ARITHMETIC
    with (raw / "minimind_agent_rl_math.jsonl").open(encoding="utf-8") as lines:
        for i, line in enumerate(lines, 1):
            record = json.loads(line)
            if len(record["gt"]) != 1 or not (result := math_candidate(record)):
                continue
            prompt, response = result[1]
            q, answer = prompt["content"], response["content"]
            expr = ARITHMETIC.findall(q)[0]
            values = [x for x in re.findall(r"\d+(?:\.\d+)?", expr)
                      if NUMBER.fullmatch(x) and Fraction(x) != Fraction(answer)]
            if values:
                yield pair("minimind_arithmetic", i, "expression:" + group_key(expr),
                           "数学计算", q, answer, values[pick(q) % len(values)], "operand_instead_of_result", q)


def verified_rows(raw):
    yield from arithmetic_rows(raw)
    yield from minimind_arithmetic(raw)
    yield from (row for row in logic_rows(raw) if pick(row["group"]) % 5 >= 2)
    yield from reading_rows(raw)
    yield from fact_rows(raw)
