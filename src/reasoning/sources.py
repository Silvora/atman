"""只转换公开训练分区的标注。source_ref 使用文件内从 1 开始的行号或题号。"""

from collections import Counter
from fractions import Fraction
import json
import re
import unicodedata
from zipfile import ZipFile

import pyarrow.parquet as pq

from ..alignment.sft.multitask import CJK, normalized
from ..alignment.sources.math import equation_value, MISSING_CONTEXT

# 入口由 scripts/download_data.sh --rl 固定版本和校验和。
SOURCES = {
    "rl_add_sub.parquet": "deepmind/math_dataset/arithmetic__add_or_sub",
    "rl_mul.parquet": "deepmind/math_dataset/arithmetic__mul",
    "rl_div.parquet": "deepmind/math_dataset/arithmetic__div",
    "rl_compare.parquet": "deepmind/math_dataset/comparison__pair",
    "rl_ape_train.parquet": "MU-NLPC/Calc-ape210k/original-splits",
    "rl_daily_ner.parquet": "peoples-daily-ner/peoples_daily_ner",
    "rl_ulner.jsonl": "Xu-913/ULNER",
    "rl_c3.zip": "CLUE/C3",
    "rl_ocnli.zip": "CLUE/OCNLI",
    "rl_wsc.zip": "CLUE/WSC2020",
    "rl_sentiment.parquet": "seamew/ChnSentiCorp",
}
TASKS = ("基础算术", "简单应用题", "数字比较", "逻辑推理", "信息提取", "阅读理解",
         "指令遵循（情感分类）", "JSON 结构化", "多轮对话理解")
NUMERIC = frozenset(TASKS[:3])
JSON_TASK = "JSON 结构化"
LABELS = {"entailment": "能推出", "contradiction": "矛盾", "neutral": "不确定"}
ENTITIES = ("人名", "机构名", "地名")
URBAN = {"LOC": "地点", "GLOC": "地点类别", "ORG": "组织", "GORG": "组织类别",
         "GPER": "人物类别", "HBY": "兴趣爱好", "LCE": "生活服务", "GDS": "商品"}
DIGITS = re.compile(r"[0-9]+")
PAIR = re.compile(r"Which is (smaller|bigger|greater): ([0-9]{1,2}) or ([0-9]{1,2})\?")
UNSUITABLE = re.compile(
    r"如表|上表|附图|右图|左图|图表|图示|图形|百分|保留|分别|几分之几|几种|几位数|"
    r"列式|算式|计算|方法|算法|方程|倍数|公因|余数|估算|近似|大约|约为|最多|至少|最大|最小|最少|"
    r"可能|填空|选择|下列|答:|[xX%_=<>#□△○☆…]|\d\.\d|\(\s*\)|\*\*|[?？].*[?？]|"
    r"(?:多少|几).*(?:多少|几)|求证|判断正误|\?\s*[^。.)]|[+×÷-][0-9]"
)


def messages(*texts):
    return [{"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(texts)]


def example(task, prompt, answer, material, *, group=None, identity=None):
    # material 用于检查已有语料，group 用于隔离同源题，identity 用于剔除冲突题。
    return dict(task=task, messages=messages(prompt) if isinstance(prompt, str) else prompt,
                answer=answer, material=material, group=group or normalized(material),
                identity=identity or normalized(material))


def arithmetic_key(a, op, b):
    if op in "+*":
        a, b = sorted((a, b))
    return f"{a}{op}{b}"


def arithmetic(question, answer, kind):
    """只接受两数的已知模板，保留减数、被减数的次序，使用精确值核验原答案。"""
    if not re.fullmatch(r"[0-9]{1,3}", answer):
        return None
    values = DIGITS.findall(question)
    if len(values) != 2 or any(len(x) > 3 for x in values):
        return None
    a, b = map(int, values)
    pattern = DIGITS.sub("N", question).removesuffix("?").removesuffix(".")
    pattern = re.sub(r"^(?:Calculate |What is |Work out )", "", pattern)
    if kind == "rl_add_sub.parquet":
        if pattern in ("N + N", "N+N", "N plus N", "Add N and N", "Add together N and N",
                       "Sum N and N", "Total of N and N", "Put together N and N"):
            op = "+"
        elif pattern in ("N - N", "N minus N", "N take away N", "Subtract N from N", "N less than N"):
            op = "-"
            if pattern in ("Subtract N from N", "N less than N"):
                a, b = b, a
        else:
            return None
    elif kind == "rl_mul.parquet" and max(a, b) <= 99 and pattern in (
            "N * N", "N*N", "N times N", "Product of N and N", "the product of N and N", "Multiply N and N"):
        op = "*"
    elif (kind == "rl_div.parquet" and 0 < b <= 99 and int(answer) <= 99
          and pattern in ("N divided by N", "Divide N by N")):
        op = "/"
    else:
        return None
    if equation_value(f"x={a}{op}{b}") != int(answer):
        return None
    key = arithmetic_key(a, op, b)
    display = {"*": "×", "/": "÷"}.get(op, op)
    return example("基础算术", f"{a} {display} {b} 等于多少？只写结果。", answer, key,
                   group=f"算术{min(a,b)}:{max(a,b)}", identity=key)


def comparison(question, answer):
    match = PAIR.fullmatch(question)
    if not match:
        return None
    direction, first, second = match.groups()
    a, b = int(first), int(second)
    smaller = direction == "smaller"
    if a == b or answer != str(min(a, b) if smaller else max(a, b)):
        return None
    pair = f"比较{min(a,b)}:{max(a,b)}"
    text = f"{first} 和 {second} 中哪个更{'小' if smaller else '大'}？只写数字。"
    return example("数字比较", text, answer, text, group=pair, identity=pair + direction.replace("greater", "bigger"))


def word_problem(row):
    question = row["question_chinese"].strip()
    q = unicodedata.normalize("NFKC", question)
    equation, gold = row["equation"], row["result"]
    # 排除图片、缺条件、近似题、答案常量占位、题面数字与标注算式不符的题目。
    if (not 10 <= len(q) <= 180 or not re.search("几|多少|多长|多远|多高|多重", q)
            or len(CJK.findall(q)) < 8
            or MISSING_CONTEXT.search(question) or UNSUITABLE.search(q)
            or not re.fullmatch(r"x=[0-9()+*/-]+", equation) or not re.fullmatch(r"[0-9]{1,3}", gold)
            or not 1 <= len(re.findall(r"[-+*/]", equation)) <= 2
            or sorted(DIGITS.findall(equation)) != sorted(DIGITS.findall(q))):
        return None
    try:
        if equation_value(equation) != Fraction(gold):
            return None
    except (SyntaxError, ZeroDivisionError, ValueError):
        return None
    return example("简单应用题", question + "\n只写数值，不写过程和单位。", gold, question,
                   group=normalized(DIGITS.sub("数值", q)))


def entity(row):
    """从 BIO 标注还原原文连续片段。单实体直接摘录，多实体按字段输出有序数组。"""
    tokens, tags = row["tokens"], row["ner_tags"]
    if len(tokens) != len(tags) or not 8 <= len(tokens) <= 200:
        return None
    text = "".join(tokens)
    items = {key: [] for key in ENTITIES}
    i = 0
    while i < len(tags):
        tag = tags[i]
        if tag == 0:
            i += 1
            continue
        if tag not in (1, 3, 5):
            return None
        j = i + 1
        while j < len(tags) and tags[j] == tag + 1:
            j += 1
        name = "".join(tokens[i:j])
        if len(name) < 2 or not CJK.search(name):
            return None
        field = items[ENTITIES[tag // 2]]
        if name not in field:
            field.append(name)
        i = j
    total = sum(map(len, items.values()))
    if not total:
        return None
    if total == 1:
        field = next(key for key in items if items[key])
        return example("信息提取", f"只摘录原文中的{field}。\n{text}", items[field][0], text)
    prompt = "从原文提取人名、机构名、地名。只输出 JSON 对象，三个键分别为人名、机构名、地名。值用数组，按出现顺序去重，没有的填空数组。\n"
    return example(JSON_TASK, prompt + text, json.dumps(items, ensure_ascii=False, separators=(",", ":")), text)


def urban(row):
    """只接受 ULNER 中连续且能按字符位置精确复原的实体，不发布联系方式。"""
    text, labels = row["text"], row["truelabel"]
    if (not labels or not set(labels) <= URBAN.keys() or not 8 <= len(text) <= 180
            or re.search(r"[0-9]{5,}|微信号|加微信|电话|QQ|@|联系方式", text, re.I)):
        return None
    fields = {}
    for tag, spans in labels.items():
        ordered = []
        for value, positions in spans.items():
            if not value.strip() or not positions:
                return None
            for pos in positions:
                if (not pos or pos[0] < 0 or pos != list(range(pos[0], pos[0] + len(value)))
                        or text[pos[0]:pos[-1]+1] != value):
                    return None
            ordered.append((min(p[0] for p in positions), value))
        if not ordered:
            return None
        fields[URBAN[tag]] = [v for _, v in sorted(ordered)]
    if sum(map(len, fields.values())) == 1:
        key = next(iter(fields))
        if len(fields[key][0]) < 2:
            return None
        return example("信息提取", f"只摘录原文中的{key}。\n{text}", fields[key][0], text)
    keys = "、".join(fields)
    prompt = f"提取以下内容，只输出 JSON 对象。键为{keys}，值为原文片段数组，按出现顺序去重。\n{text}"
    return example(JSON_TASK, prompt, json.dumps(fields, ensure_ascii=False, separators=(",", ":")), text)


def reading(lines, item, dialogue):
    question, choices, gold = item["question"], item["choice"], item["answer"]
    if (not 2 <= len(choices) <= 4 or not all(x.strip() for x in choices)
            or len(set(map(normalized, choices))) != len(choices) or gold not in choices
            or not question.strip() or not all(line.strip() for line in lines)):
        return None
    context = "\n".join(lines)
    options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", choices))
    prompt = f"{question}\n{options}\n只回答正确选项的字母。"
    answer = "ABCD"[choices.index(gold)]
    if dialogue:
        # 保留原始说话人标签。奇数句时把末句与追问合在用户消息里，绝不补造发言。
        if len(lines) < 2 or lines[0][0] not in "男女":
            return None
        first = lines[0][0]
        if any(not re.match(r"^[男女][:：]", line) or (line[0] == first) != (i % 2 == 0)
               for i, line in enumerate(lines)):
            return None
        turns = list(lines)
        if len(turns) % 2:
            turns[-1] += "\n根据以上对话，" + prompt
        else:
            turns.append("根据以上对话，" + prompt)
        history = messages(*turns)
    else:
        history = messages(context + "\n" + prompt)
    return example("多轮对话理解" if dialogue else "阅读理解", history, answer, context,
                   identity=normalized(context + question))


def inference(row):
    label = row["label"]
    # 仅用五人中至少四人同意的标注，排除无复核记录。
    if label not in LABELS or sum(row.get(f"label{i}") == label for i in range(5)) < 4:
        return None
    a, b = row["sentence1"].strip(), row["sentence2"].strip()
    if not a or not b:
        return None
    prompt = f"前提：{a}\n判断：{b}\n两者的关系是什么？只回答能推出、矛盾或不确定。"
    return example("逻辑推理", prompt, LABELS[label], a + b, group=normalized(a))


def coreference(row):
    text, target = row["text"], row["target"]
    a, b = target["span1_text"], target["span2_text"]
    if row["label"] not in ("true", "false") or not a or not b or text.count(b) != 1:
        return None
    for i, word in enumerate((a, b), 1):
        start = target[f"span{i}_index"]
        if text[start:start + len(word)] != word:
            return None
    return example("逻辑推理", f"{text}\n文中的「{b}」指「{a}」吗？只回答是或否。",
                   "是" if row["label"] == "true" else "否", text, identity=normalized(text + a + b))


def sentiment(row):
    text = row["text"].strip()
    if row["label"] not in (0, 1) or not 10 <= len(text) <= 400 or not CJK.search(text):
        return None
    return example("指令遵循（情感分类）", "判断评论的整体情感。只输出正面或负面。\n" + text,
                   ("负面", "正面")[row["label"]], text)


def candidates(path, counts: Counter):
    """扫描所有训练行，忽略压缩包内的 dev/test。行号始终在过滤之前计算。"""
    name = path.name
    if name == "rl_ulner.jsonl":
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream, 1):
                counts["read"] += 1
                yield f"{name}:{i}", urban(json.loads(line))
    elif name == "rl_c3.zip":
        with ZipFile(path) as archive:
            for member in ("d-train.json", "m-train.json"):
                for i, (lines, questions, _) in enumerate(json.loads(archive.read(member)), 1):
                    for j, item in enumerate(questions, 1):
                        counts["read"] += 1
                        yield f"{name}:{member}:{i}:{j}", reading(lines, item, member == "d-train.json")
    elif path.suffix == ".zip":
        member, check = ("train.50k.json", inference) if name == "rl_ocnli.zip" else ("train.json", coreference)
        with ZipFile(path) as archive, archive.open(member) as stream:
            for i, line in enumerate(stream, 1):
                counts["read"] += 1
                yield f"{name}:{member}:{i}", check(json.loads(line))
    else:
        functions = {"rl_ape_train.parquet": word_problem, "rl_daily_ner.parquet": entity,
                     "rl_sentiment.parquet": sentiment}
        columns = ["question_chinese", "equation", "result"] if name == "rl_ape_train.parquet" else None
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(16384, columns=columns):
                if name in functions:
                    for row in batch.to_pylist():
                        counts["read"] += 1
                        yield f"{name}:{counts['read']}", functions[name](row)
                else:
                    # HF 的 DeepMind 转换分区把原始 bytes 存成 b'...\n' 字符串。
                    for question, answer in zip(*(c.to_pylist() for c in batch.columns), strict=True):
                        counts["read"] += 1
                        if not re.fullmatch(r"b'[0-9]{1,3}\\n'", answer) or not (
                                question.startswith("b'") and question.endswith("\\n'")):
                            counts["outside_scope_or_invalid"] += 1
                            continue
                        q, gold = question[2:-3], answer[2:-3]
                        row = comparison(q, gold) if name == "rl_compare.parquet" else arithmetic(q, gold, name)
                        yield f"{name}:{counts['read']}", row
