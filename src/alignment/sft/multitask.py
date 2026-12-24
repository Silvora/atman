"""复用中文任务筛选与评测隔离规则，入口构建已发布的多任务 SFT 语料。"""

import hashlib
import json
import re
import unicodedata

import pyarrow.parquet as pq

from ..data import ROOT, _conversation

SEED = 4217
CJK = re.compile(r"[\u3400-\u9fff]")
BAD = re.compile(
    r"<\||<think|</think|[\ufffd]|https?://|\[你的|\[您的|\[插入|\[姓名|（此处|以下省略|"
    r"作为(?:一个|一名)?(?:AI|人工智能|语言模型)|作为一[个名].{0,5}助手|我是一[个名].{0,5}助手|"
    r"你是(?:一个|一名)|虚构身份|扮演|主[人子]|工具调用|函数调用|调用工具|工具列表|系统提示|"
    r"代码|编程|算法实现|服务器|终端命令|[枪毒赌爆]|[性]交|杀害|自杀|开药|用药|"
    r"药物|症状|医疗|疾病|服用|剂量|手术|癌症|诗词|诗歌|首诗|古诗|诗句|电影|演员|歌手|\d{2,}字|股价|诉讼|确诊|投资建议|股票|确切诊断|AI助手|政治|总统|\{\{|</?tool|(?i:ChatGPT|as an AI)"
)
BAD_ANSWER = re.compile(
    r"请(?:您|你)?提供(?:更多|具体|详细|完整)|没有提供|没有给出|缺少(?:上下文|具体|详细)|"
    r"无法(?:确定|提供|回答)|请补充|以便我|我的回答是正确|此处省略|抱歉|^好的[，。].{0,10}可以帮|"
    r"我(?:曾经|亲自|小时候|昨天去|刚刚去)|请提供|我不确定您|^参考答案[:：]"
)
END = re.compile(r"""[。？！!?.”’」』）》)\]"']$""")
# 开放语料依据请求内容分组，便于筛选和抽检。可核验任务使用上游标注。
INTENTS = (
    ("翻译", r"翻译|译成|译为|怎么用英语说"),
    ("摘要与标题", r"摘要|总结|概括|起.{0,3}标题|拟.{0,3}标题"),
    ("改写润色", r"改写|润色|换个说法|重写|修正.{0,3}语法|语气.{0,4}表达"),
    ("写作与表达", r"帮.{0,3}写|写一|拟一|写出.{0,6}(文案|短文|祝福)|造句|写.{0,4}(短信|通知|邮件|对联)"),
    ("实用建议", r"怎么办|怎么做|如何|建议|小技巧|小窍门|有什么办法|该怎么|该怎样"),
    ("知识解释", r"为什么|为何|什么是|是什么|区别|解释|原因|原理|含义|什么意思"),
    ("阅读理解", r"根据|阅读|文中|文段|短文|这段|提到|这句话|作者"),
)
PATTERNS = [(name, re.compile(expr)) for name, expr in INTENTS]


def normalized(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def user_keys(messages):
    return [normalized(m["content"]) for m in messages if m["role"] == "user"]


def excluded_prompts(root, *, include_22_task_suite=True):
    keys = set()
    for name in ("sft_heldout", "eval_tasks", "sft_small"):
        pf = pq.ParquetFile(root / f"data/raw/{name}.parquet")
        for batch in pf.iter_batches(batch_size=256, columns=["messages"]):
            for messages in batch.column(0).to_pylist():
                if name == "sft_small":
                    # 与通用 SFT 准备程序相同的切分，防止验证题混回本次专项训练。
                    turns, reason = _conversation(messages)
                    if reason:
                        continue
                    digest = hashlib.sha256(json.dumps(turns, ensure_ascii=False, separators=(",", ":")).encode()).digest()
                    if int.from_bytes(digest[:8], "big") >= 2**64 * 2 // 100:
                        continue
                keys.update(user_keys(messages))
    # 原始题在套入材料或答案格式之前也要排除。
    from ...pretraining.supplement import logiqa
    raw = root / "data/raw"
    if (raw / "ape210k_valid.jsonl").exists():
        with (raw / "ape210k_valid.jsonl").open(encoding="utf-8") as stream:
            keys.update(normalized(json.loads(line)["original_text"]) for line in stream)
    for name in ("logiqa_eval.txt", "logiqa_test.txt"):
        if (raw / name).exists():
            keys.update(normalized(ctx) for ctx, *_ in logiqa(raw / name))
    suites = ["multitask_zh.jsonl"]
    if include_22_task_suite:
        suites.append("multitask_22_zh.jsonl")
    for name in suites:
        for line in (root / "data/eval" / name).read_text(encoding="utf-8").splitlines():
            keys.update(user_keys(json.loads(line)["messages"]))
    return keys


def natural_candidate(messages, *, full_history=False, restrict_advice_topics=True):
    """仅选有完整历史的前缀；绝不截断正文或用缺失上下文的孤立追问训练。"""
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    # 工具轨迹可能包含只有调用结果才能回答的问题。
    if any(m["role"] not in ("user", "assistant") or m.get("tool_calls") for m in messages):
        return None
    # 从长对话的开头取完整轮次，避开经常指向已滑出上下文的最后一个问题。
    if not full_history and len(messages) > 6:
        messages = messages[:4]
    if any(m["role"] != ("user", "assistant")[i % 2] for i, m in enumerate(messages)):
        return None
    if messages[-1]["role"] != "assistant":
        return None
    texts = [m["content"].strip() for m in messages]
    if not all(texts) or sum(map(len, texts)) > 1100 or any(BAD.search(t) for t in texts):
        return None
    q, a = texts[-2:]
    if len(CJK.findall(q)) < 3 or len(a) > 320 or not END.search(a) or BAD_ANSWER.search(a):
        return None
    if re.search(r"我曾|我个人(的|认为)|我的朋友|我的家人|我最喜欢|当我还是|我小时候|我有次|我昨天|我亲身|作为.{0,8}(专家|工程师|教师)|"
                 r"[a-zA-Z].{0,2}[\u4e00-\u9fff]{1,3}[a-zA-Z]", a) and "翻译" not in q:
        return None
    if len(q) < 5 or q.endswith(("：", ":")) or normalized(q) == normalized(a):
        return None
    if q.startswith(("请回答这个问题", "请回答问题", "以下是一段两人的对话")):
        return None
    group = next((name for name, regex in PATTERNS if regex.search(q)), None)
    if re.search(r"研究表明|情感共鸣|最小参数|意义感|存在感|主观感受|未来十年|近(来|日|期)有没有|你最近有没有|"
                 r"如果人类|如果.{1,20}世界|法律|伦理|智能体|自主性|碳捕捉|主权|神经科学|我最想|所谓的|"
                 r"\bAI\b|人工智能|预测未来|发行年份|实时天气|今天.{0,8}天气|汇率|请预测|你存在|"
                 r"提供.{0,8}文本|提供.{0,8}文章|Please provide|需(?:要)?您提供|无法直接|"
                 r"^[A-Za-z ]{15,}|[A-Za-z]{3,}[\u4e00-\u9fff]{1,4}[A-Za-z]{3,}", q + "\n" + a, re.I):
        return None
    if group in {"改写润色", "摘要与标题", "翻译", "阅读理解"}:
        # 要求处理的原文应当出现于指令主体，或出现在保留下来的上文。
        supplied = (len(messages) > 2 and max(map(len, texts[:-2])) >= 32
                    or len(q) >= 40 and any(token in q for token in ("：", ":", "\n", "“", '"', "「", "。", "，")))
        if not supplied:
            return None
    if restrict_advice_topics and group == "实用建议" and not re.search(
        r"时间|学习|家里|家具|房间|出门|收纳|清洁|厨房|做饭|做菜|衣服|植物|花盆|"
        r"书籍|读书|读写|睡眠|休息|作息|工作|同事|朋友|孩子|家人|运动|锻炼|沟通|"
        r"旅行|旅游|校园|学校|老师|学生|效率|记忆|复习|翻阅|习惯|阅读|情绪|心情|"
        r"创作|写作|跑步|游泳|自行车|摄影|爱好|公交|购物|整理|家务|养护|烹饪", q):
        return None
    if group != "翻译" and (len(CJK.findall(a)) < 4 or len(CJK.findall(a)) < len(a) * .39):
        return None
    # 中英文互译需要实际给出原文；“请翻译以下句子。”这样的悬空指令丢弃。
    if group == "翻译" and len(messages) == 2 and len(q) < 15:
        return None
    # 同一个答案中反复列出相同句子并非良好的自然收尾示范。
    sentences = [normalized(s) for s in re.split("[。？！!?\n]", a) if len(normalized(s)) >= 6]
    if len(sentences) != len(set(sentences)):
        return None
    return group or ("多轮交流" if len(messages) > 2 else "其他中文问答"), messages


if __name__ == "__main__":
    from .build_multitask import main
    main()
