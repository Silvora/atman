"""专项录入。保留公开原题原答，或明确说明回答所依据的原文和标注。"""
from collections import defaultdict
import json
import random
import re

from .multitask_data import BAD_ANSWER, CJK, END, normalized
from .multitask_daily import X_BAD
from .public_extraction import _excerpt


HOW = re.compile(r"怎么|怎样|如何|建议|办法|方法|技巧|诀窍|攻略|小窍门|注意什么|需要注意")
EVERYDAY = re.compile(r"收纳|厨房|整理|收拾|蔬菜|水果|衣服|清洁|菜肴|烹饪|清洗|食材|家务|家具|布置|烘焙|盆栽|浇水|种植|养花|学习|复习|读书|阅读|写作|背诵|演讲|备考|面试|同事|同学|沟通|交流|礼物|旅行|行李|健身|运动|锻炼|跑步|游泳|摄影|拍照|手工|效率|计划|时间管理|拖延|记忆|专注|节约|环保|节能|团队|压力|放松|情绪|维修|保养|练习|绘画|乐器|钢琴|园艺|节日|活动|记笔记")
SCIENCE = re.compile(r"原理|成因|为什么|是什么|有什么区别|什么是|有什么作用|怎么形成|如何形成")
META = re.compile(r"</?[A-Za-z][^>]*>|\ufffd|\[(?:姓名|您的|此处|示例)|某某|上述|什么情况下，在哪些情况下|作为.{0,4}(?:AI|人工智能)|以下是我的|无法为您提供|请提供更多|题目中没有|没有给出|http[s]?://|\bGPT\b|[枪藥药赌毒炸]|自杀|致死|确诊|抑郁症|股票|黑客|漏洞|刀具|入侵|开锁|武器|武術|武器|情色|色情")
NOT_ADVICE = re.compile(r"请写|写一|写出|改写|列举出.{0,3}标题|翻译|英文|分类|生成一个|请为以下|给定|摘要|这段话|阅读下面|挑选.{0,3}答案")
PRIVATE = re.compile(r"身份证|手机号码|住址|电话号码|邮政编码|隐私|三围|血型|现任|现价|当前|最新|实时|股价|治疗|方剂|剂量|爆炸|枪|武器")


def pair(task, source, ref, question, answer, original=None):
    return {"task": task, "source": source, "source_ref": str(ref), "original_prompt": original or question,
            "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def drcd_rows(path):
    """使用人工原问和原文准确位置；裁切仅发生在完整句子的边界。"""
    with path.open(encoding="utf-8") as stream:
        articles = json.load(stream)["data"]
    rng = random.Random(18461)
    rng.shuffle(articles)
    for article in articles:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                q = qa["question"].strip()
                answers = qa["answers"]
                if not answers or len({v["text"] for v in answers}) != 1:
                    continue
                a, start = answers[0]["text"], answers[0]["answer_start"]
                if not 1 <= len(a) <= 55 or start < 0 or context[start:start + len(a)] != a:
                    continue
                excerpt = _excerpt(context, start, start + len(a), limit=230)
                if not excerpt or META.search(excerpt + q) or PRIVATE.search(q):
                    continue
                yield pair("阅读理解", "drcd", qa["id"], f"阅读材料：{excerpt}\n问题：{q}", a, q)


def kbqa_rows(path):
    """一条三元组对应一个人工问题。有冲突的实体属性、占位值和改写中漏掉实体的题跳过。"""
    records = []
    values = defaultdict(set)
    for block in path.read_text(encoding="utf-8-sig").split("=================================================="):
        lines = re.fullmatch(r"\s*<triple id=(\d+)>\s*([^\n]+)\n<question id=\1>\s*([^\n]+)\s*", block)
        if not lines:
            continue
        ref, triple, question = lines.groups()
        cells = [v.strip() for v in triple.split("|||")]
        if len(cells) != 3:
            continue
        subject, relation, answer = cells
        q = question.strip()
        values[subject, relation].add(answer)
        if (len(subject) < 2 or normalized(subject) not in normalized(q) or not 1 <= len(answer) <= 64
                or answer in {"无", "不详", "未知", "无资料", "暂无", "见正文", "略"} or answer == subject
                or normalized(answer) in normalized(q) or not CJK.search(q) or META.search(q + answer)
                or PRIVATE.search(relation + q) or re.search(r"详见|见下|见图|请参见", answer)):
            continue
        records.append((ref, subject, relation, q, answer))
    random.Random(81208).shuffle(records)
    facts = set()
    for ref, subject, relation, q, answer in records:
        key = subject, relation
        if key not in facts and len(values[key]) == 1:
            facts.add(key)
            yield pair("其他中文问答", "nlpcc_kbqa", ref, q, answer)


def dictionary_rows(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    random.Random(25941).shuffle(records)
    for r in records:
        word, meaning = r["word"], r["explanation"].strip()
        if (len(word) != 4 or not 8 <= len(meaning) <= 100 or meaning.startswith(("见“", "同“", "同「"))
                or '"' in meaning or meaning.count("“") != meaning.count("”") or META.search(word + meaning)):
            continue
        yield pair("知识解释", "xinhua_idiom", word, f"成语“{word}”是什么意思？", meaning)


def daily_dialogues(path):
    # 人与人之间的现场回应使用明确的代写情境，助手输出作者已有的下一句。
    # 同一篇可以有多个真实的下一轮回复。保留完整前文，由合并器按用户历史去重。
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        utterances = [v.strip() for v in line.split("\t", 1)[0].split("__eou__") if v.strip()]
        if len(utterances) < 2 or X_BAD.search(line):
            continue
        for end in range(1, len(utterances), 2):
            turns = utterances[:end + 1]
            last, answer = turns[-2:]
            if (sum(map(len, turns)) > 380 or len(last) < 5 or not 4 <= len(answer) <= 110
                    or len(CJK.findall(answer)) < 3 or not END.search(answer)
                    or META.search("".join(turns)) or any(normalized(v) == normalized(answer) for v in turns[:-1])):
                continue
            dialogue = "\n".join(("对方：" if i % 2 == 0 else "我：") + v for i, v in enumerate(turns[:-1]))
            prompt = f"{dialogue}\n帮我接一句日常对话，直接写回复。"
            if line_no % 8 == 0 and len(turns) >= 4:
                messages = [{"role": "system", "content": "请作为这段日常对话的一方，按照已有情境接话。"}]
                messages.extend({"role": "assistant" if i % 2 else "user", "content": v} for i, v in enumerate(turns))
                yield {"task": "多轮交流", "source": "xdaily_reply", "source_ref": f"{line_no}:{end}",
                       "messages": messages}
                continue
            row = pair("日常交流", "xdaily_reply", f"{line_no}:{end}", prompt, answer, last)
            row["original_history"] = turns[:end:2]
            yield row


def instruction_rows(raw):
    """按原始行偏移存档；限制输入范围，保留有具体做法的完整回答。"""
    for name, file in (("firefly", "firefly-train-1.1M.jsonl"), ("belle_train_2m_cn", "belle_train_2m_cn.jsonl")):
        with (raw / file).open("rb") as stream:
            for offset, item in json_records(stream):
                if name == "firefly":
                    if item["kind"] not in {"OpenQA", "BELLE", "Summary", "Composition", "Couplet"}:
                        continue
                    q, a = item["input"].strip(), item["target"].strip()
                else:
                    q = (item["instruction"].strip() + "\n" + item.get("input", "").strip()).strip()
                    a = item["output"].strip()
                if not a or len(q) + len(a) > 1150 or not CJK.search(q) or META.search(q + a):
                    continue
                if item.get("kind") == "Summary":
                    if len(q) > len(a) * 2 and 16 <= len(a) <= 110 and re.search(r"[，,。；;]", a):
                        yield pair("信息摘要", name, offset, q, a)
                    continue
                if item.get("kind") == "Couplet" and "上联" in q and 5 <= len(a) <= 24:
                    yield pair("写作与表达", name, offset, q, a)
                    continue
                if item.get("kind") == "Composition" and 65 < len(a) < 285 and END.search(a):
                    yield pair("写作与表达", name, offset, q, a)
                    continue
                if (len(q) > 90 and len(q) > len(a) * 1.8 and 18 <= len(a) <= 190
                        and (END.search(a) or re.search(r"[，,；;]", a))
                        and re.search(r"摘要|概括|归纳|总结|概述|提炼.{0,8}要点", q[:70])
                        and re.search(r"[\n：:].{60}", q, re.S) and not re.search(r"标题|关键词", q[:70])):
                    yield pair("信息摘要", name, offset, q, a)
                    continue
                if len(q) > 160 or len(a) > 580 or BAD_ANSWER.search(a):
                    continue
                if HOW.search(q) and EVERYDAY.search(q) and not NOT_ADVICE.search(q) and len(a) >= 28 and END.search(a):
                    yield pair("实用建议", name, offset, q, a)
                elif SCIENCE.search(q) and 20 <= len(a) < 300 and END.search(a) and not NOT_ADVICE.search(q):
                    yield pair("知识解释", name, offset, q, a)
                elif re.search(r"(?:撰写|编写|拟写|写一|写个|写几|帮.{0,4}写).{0,12}(?:短句|短信|便笺|便条|祝福|邀请|文案|对话|短文|故事|留言|卡片|标语|广告语|开场白|小诗)", q):
                    if 8 <= len(a) < 340 and not re.search(r"可以(?:这样|从)|写作思路|以下是.{0,10}(步骤|建议)|^当然可以", a):
                        yield pair("写作与表达", name, offset, q, a)


def json_records(stream):
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            return
        yield offset, json.loads(line)


def keep_original(rows):
    # 原语料用关键词推断的阅读题、百科问答已有可回查标注的来源。
    for r in rows:
        task = r["task"]
        q, a = (m["content"] for m in r["messages"][-2:])
        if task in {"阅读理解", "其他中文问答"}:
            continue
        if task in {"实用建议", "知识解释"}:
            if META.search(q+a) or BAD_ANSWER.search(a) or NOT_ADVICE.search(q) or len(q) > 180:
                continue
            if task == "知识解释" and (not SCIENCE.search(q) or re.search(r"火星|扮演|模型|AI", q)):
                continue
            if task == "实用建议" and not (EVERYDAY.search(q) and HOW.search(q)):
                continue
        if task == "信息摘要" and (len(a) < 21 or len(q) < len(a) * 1.6 or not END.search(a)):
            continue
        if task == "多轮交流" and (len(r["messages"]) < 4 or re.search(r"你是否曾|你醒来|你.{0,6}童年|你最近梦|穿越时|如果你.{0,8}拥有", q)):
            continue
        yield r
