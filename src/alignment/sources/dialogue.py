"""从公开对话与问答语料选择可用的中文训练样本。"""

import hashlib
import json
import random
import re
from collections import defaultdict

from ..sft.multitask import BAD, BAD_ANSWER, CJK, END, normalized, user_keys
from .structured import _excerpt


# 日常对话

SOCIAL = re.compile(
    r"跟.{0,8}(说|聊|相处|交流|沟通)|和.{0,8}(说|聊|相处|交流|沟通)|与.{0,8}(相处|交流|沟通)|"
    r"向.{0,8}(道歉|表达|道谢|倾诉|开口)|怎么.{0,6}(安慰|回应|搭话|告别|拒绝|回复|开口)|"
    r"打个招呼|打招呼|鼓励我|好久不见|打气|感谢你|谢谢你|聊聊|聊天|陪我|你真好|"
    r"你.{0,6}(喜欢|更想|想吃|想聊)|安慰|不好意思|没想到|真开心|我.{0,8}(有点|感觉|觉得|终于|想聊|紧张|开心|很累|难过|很烦|高兴|失望|焦虑|兴奋|不开心|舍不得)|"
    r"我.{0,8}(今天|最近|这几天|昨天|周末|明天|平时|最喜欢)|"
    r"今天.{0,10}(好开心|好高兴|终于|好累|心情|好烦|有点)|我和|我跟|我的(朋友|同事|室友|同学|家人)|"
    r"有人.{0,5}(问我|跟我说)|朋友.{0,6}(说|问|请|邀|想|告诉|来|给|推荐|见面)|"
    r"(如何|怎么|怎样).{0,8}(委婉|礼貌|破冰|打破尴尬|鼓励|拒绝|开导|聊天|赞美|感谢|致谢|表达关心|安慰)|"
    r"见面.{0,8}(说|讲|聊)|找.{0,4}话题|早上好|再见啦|晚上好|早安|晚安"
)
TOPIC = re.compile(
    r"你|朋友|同事|家人|邻居|室友|同学|团队|同伴|同桌|老师|父母|哥哥|姐姐|妹妹|弟弟|家里|"
    r"心情|紧张|开心|有趣|高兴|见面|快乐|难过|烦恼|散步|周末|期待|休息|问候|温暖|鼓励|生活|"
    r"搬家|生日|排队|上班|放假|旅行|骑车|读书|运动|摄影|读完|兴趣|放松|公园|玩|学习|学校|上台|考试|面试|工作"
)
NON_CHAT = re.compile(
    r"翻译|生成|摘要|标题|总结|文案|故事梗概|写一|改写|润色|续写|创作|模拟|列举|请列|请设计|"
    r"数学|计算|函数|编程|代码|算法|整型|语法|英文|英语|拼音|成语|历史上|作者|文章|课文|"
    r"扮演|角色[扮演]|语料|系统|模型|虚拟|助手|认知|技术|科技|哲学|"
    r"政治|选举|宗教|医学|病|处方|症状|治疗|犯罪|主义|自杀|心理咨询|想死|"
    r"人工智能|\bAI\b|传感器|货币|股价|新闻|网上查|<<|[<>]|@|#|[\[\]{}]"
)
BAD_REPLY = re.compile(
    r"作为|很抱歉|抱歉.{0,8}无法|我无法|我不能|本模型|如果您有任何|请提供|我最喜欢|"
    r"我.{0,5}(曾经|亲身|亲自|昨天|上周|小时候|年轻时|最近在|看过|去过|认识|周末去|常去|"
    r"刚刚|刚才|刚买|刚看|买过|从小|听过|每天|朋友|家人|最爱|也有过|养过|一直在研究)|"
    r"我的(父|母|爷爷|奶奶|家人|童年|工作|经历|身体|生活中|朋友)|我今年\d|社会发展|"
    r"以下.{0,4}(是|建议)|^当然可以[。！]|首先.{0,80}其次.{0,80}最后|哈哈哈.{0,4}哈哈哈|"
    r"您还有什么问题|作为一个|作为一名|有什么问题随时|我不能提供|我没有.{0,8}(情绪|感情|身体|偏好|经历)|"
    r"我.{0,4}(能感受到|有幸|最近读|最近看|最近发现|童年|是一名)|"
    r"个人观点|输入有误|信息不足|补充.{0,4}(信息|细节)|今天的天气|天气预报|联系我|线上客服|手机号码|\d{8,}"
)
ENDING = re.compile(r"""[。！？!?…~～”’）)](?:[\s\U0001f300-\U0001faff\u2600-\u27ff\ufe0f]*)$""")


# XDailyDialog Chinese train split. 原始 DailyDialog 与译版语料采用 CC BY-NC-SA 4.0。
# 本项目筛选原文并选择监督轮次。作者及原始许可见
# https://github.com/liuzeming01/XDailyDialog/tree/6e7ecf54c9f169215b4b8c18995c7aac74117127#8-license
XDAILY_URL = ("https://raw.githubusercontent.com/liuzeming01/XDailyDialog/"
              "6e7ecf54c9f169215b4b8c18995c7aac74117127/data/zh_train_human.txt")
XDAILY_SHA256 = "cb34993c5c3eb7a8c6d3e620fba7f54a1677e4151860497e726ac5d4a96b7bf2"
PERSONAL = re.compile(r"我(曾|平时|常常|通常|从来|记得|觉得自己|喜欢去|特别喜欢|很喜欢|比较喜欢)|"
                      r"在我看来|我的(感觉|心情|心事|最爱|假期)|"
                      r"(我|自己|最近|今天|昨天|刚|刚刚|以前).{0,9}(朋友一起|朋友去|去了|看了|去了趟|买了|遇到一|做了|学了一|读了一|看到窗外|发现阳光|发现了一|吃了|听了一|拍了|尝试了|忙着|正在准备)|"
                      r"今天.{0,6}(阳光|微风|心情|天气)|心情.{0,5}(平静|愉快|不错|很好)|"
                      r"最近.{0,12}(去了|工作中|看书|听点|备考|迷上|玩了|忙于|喜欢|读了)|我的职责|我的状态|我的生活")
X_BAD = re.compile(r"裸|艳照|性爱|性交|毒品|枪|自杀|炸弹|暴力|妓女|嫖|法轮|\d{8,}|电话号码|我的地址|开药|药量|处方|诊断|你妈的|操你|混蛋|蠢货|傻逼|去死|卑鄙|歧视|杀死|干掉|黑鬼|狗娘|胸罩|屠杀")
# 只选可用于普通聊天的轮次；避免助手声称自己是现实人物或承诺现场服务。
X_PERSONA = re.compile(
    r"我的(爸爸|妈妈|女儿|儿子|妻子|丈夫|家|学生|同事|车|房|书|办公室|兄弟|老板|朋友|意思是我)|"
    r"我们(学校|酒店|公司|供应|供应商|饭店|餐厅|店|将向|会为|有|准备|在|这里|的)|"
    r"(给|借|带|送|开车|载|发给|帮|替)你.{0,5}(拿|找|订|取|叫车|搬|打电话|打包|预订|检查)|"
    r"我(们)?(明天|昨天|今天|去年|上周|晚上|一会|待会|马上|去|来|住|叫|家|带|请你|负责|会|帮|要|有|就|得|买|刚|穿|和|在|最|曾|从|上|下|认识|也有|们是|们要|给你|喜欢|爱|需要)|"
    r"我.{0,5}(看见|见过|开车|结婚|玩过|使用过|小时候|那儿|受伤)|请跟我|请这边|请出示|要预订|送到府上|请付款|欢迎光临|这是您的|这是你的|排队取号|在这儿签字|让我看看|您贵姓"
)


ASSISTANT_CHAT = re.compile(
    r"你(可以|要不要|喜欢|觉得|打算|有没|想|还好|试|会|应该|不妨|感觉|怎么|平时|的意思|呢)|"
    r"你们|听(起来|上去)|难怪|当然|没关系|不客气|谢谢|祝你|很棒|太棒|太好|真(好|棒|不错|有趣)|"
    r"好主意|别(紧张|担心|着急)|什么意思|为什么|有道理|原来|真的吗|那后来|有意思|"
    r"要不要|会不会|怎么办|是什么|怎么(样|做到|发现)|比如|例如|因为|一般(来说|会)|通常|"
    r"或许|也许|最好|不如|不妨|建议|试试|可能是|确实|说得对|挺好|恭喜|感谢|难过|心情|可惜"
)
SCENE = re.compile(
    r"房间号|[0-9]+房间|先生，|女士，|服务员|前台|账单|这张票|我的票|护照|接电话|转接|"
    r"给我(一份|一张|一杯)|给您|给你，|点菜|点餐|这是您|信用卡|银行卡|签字|"
    r"请稍(候|等)|请坐|请进|你在(这儿|哪儿)|留个电话|我[们].{0,8}(公园|见到|拍照|玩得|去过|庆祝)|"
    r"我也.{0,6}(刚|买过|经历过|有过)|我以前|这(里|儿)是|我叫|在场|我穿|我昨晚|我等你"
)


def xdaily_records(path, blocked, tokenizer, existing, used_answers, needed, *, later_turns=False):
    """按原中文训练集保留对话前缀。每则对话先取一例，再尝试不同轮次。"""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != XDAILY_SHA256:
        raise ValueError(f"中文口语训练源校验失败，请从 {XDAILY_URL} 获取 {path}")
    candidates = []
    for line_id, line in enumerate(content.decode("utf-8").splitlines(), 1):
        text, *_ = line.split("\t")
        turns = [t.strip() for t in text.split("__eou__") if t.strip()]
        if len(turns) < 2 or X_BAD.search(text):
            continue
        choices = []
        ends = range(14, len(turns) + 1, 2) if later_turns else range(2, min(len(turns), 12) + 1, 2)
        for end in ends:
            prefix = turns[:end]
            q, a = prefix[-2:]
            if len(q) < 5 or not 8 <= len(a) <= 160 or len(CJK.findall(a)) < len(a)*.50:
                continue
            if len(CJK.findall(q)) < 4 or normalized(q) == normalized(a) or not ENDING.search(a):
                continue
            if any(len(t) > 220 or normalized(t) in blocked for t in prefix):
                continue
            if not ASSISTANT_CHAT.search(a) or any(SCENE.search(t) for t in prefix):
                continue
            if any(X_PERSONA.search(t) or BAD_REPLY.search(t) or PERSONAL.search(t) for t in prefix[1::2]):
                continue
            choices.append(prefix)
        if choices:
            random.Random(line_id + 4157).shuffle(choices)
            candidates.append((line_id, choices))
    random.Random(5381).shuffle(candidates)
    result = []
    for choice_idx in range(max((len(choices) for _, choices in candidates), default=0)):
        for line_id, choices in candidates:
            if choice_idx >= len(choices):
                continue
            turns = choices[choice_idx]
            # 旧的定额抽样偏好不同的末问和末答。全量模式保留不同的完整
            # 对话历史，重复历史由所有来源共享的最终去重处理。
            if needed is not None:
                key, ans_key = normalized(turns[-2]), normalized(turns[-1])
                if key in existing or ans_key in used_answers:
                    continue
            messages = [{"role": "assistant" if i % 2 else "user", "content": t} for i, t in enumerate(turns)]
            if any(k in blocked for k in user_keys(messages)):
                continue
            enc = tokenizer.encode_batch([m["content"] for m in messages], add_special_tokens=False)
            if 1 + len(enc) * 2 + sum(len(e.ids) for e in enc) > 512 or len(enc[-1].ids) > 160:
                continue
            result.append(dict(task="日常交流", messages=messages, source="xdailydialog_zh",
                               source_ref=f"zh_train_human.txt:{line_id}:turns:1-{len(turns)}"))
            if needed is not None:
                existing.add(key)
                used_answers.add(ans_key)
                if len(result) >= needed:
                    return result
    return result


def daily_pairs(messages, *, full_history=False):
    if not isinstance(messages, list) or len(messages) < 2 or (not full_history and len(messages) > 32):
        return
    for message in messages:
        if message.get("role") not in ("user", "assistant") or not isinstance(message.get("content"), str):
            return
    # 从一段对话中只选择合适的完整前缀，避免把依赖上文的回复拆开。
    previous = []
    limit = len(messages) - 1 if full_history else min(len(messages) - 1, 8)
    for pos in range(0, limit, 2):
        user, assistant = messages[pos:pos+2]
        if user["role"] != "user" or assistant["role"] != "assistant":
            break
        q, a = user["content"].strip(), assistant["content"].strip()
        if not q or not a or len(q) + len(a) > 520 or NON_CHAT.search(q) or BAD.search(q+a):
            break
        previous.extend([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
        if not (4 <= len(q) <= 160 and 4 <= len(a) <= 220 and len(CJK.findall(a)) >= len(a) * .52):
            continue
        if not SOCIAL.search(q) or not TOPIC.search(q) or NON_CHAT.search(a) or BAD_REPLY.search(a):
            continue
        if not ENDING.search(a) or normalized(q) == normalized(a):
            continue
        sentences = [normalized(s) for s in re.split("[。？！!?\n]", a) if len(normalized(s)) >= 6]
        if len(sentences) != len(set(sentences)) or PERSONAL.search(a) or SCENE.search(q + a):
            continue
        yield pos, list(previous)


def ordinary_reply(row):
    """区分能自然应答的聊天与需真人身份、现场行动的台词。"""
    a = row["messages"][-1]["content"]
    if row["source"] == "xdailydialog_zh":
        a = re.sub(r"我(认为|觉得|理解|相信|猜|想说|建议|明白|懂|同意|很好奇)", "", a)
        return not re.search(r"我|给[您你][。！]|给[您你]，|先生|女士|太太|[您你]的证件|找您|请拿好", a)
    return not re.search(r"(最近|今天|往年|有一次|过年的时候).{0,16}(朋友|同学|亲戚|家人|忙于|拍照|我去了)|"
                         r"我.{0,12}(散步|运动|购物|备考|长大|出门|过生日|旅行)|我陪你去|之前我|和朋友们|在公园.{0,4}遇见", a)


# 阅读、常识与指令问答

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


def kbqa_facts(path):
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
            yield ref, subject, relation, q, answer


def kbqa_rows(path):
    for ref, _, _, q, answer in kbqa_facts(path):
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
