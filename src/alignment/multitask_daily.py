"""筛选 MiniMind 和 XDailyDialog 中文训练分区中已有的日常对话轮次。

XDailyDialog: A Multilingual Parallel Dialogue Corpus（ACL 2023）
Zeming Liu, Ping Nie, Jie Cai, Haifeng Wang, Zheng-Yu Niu, Peng Zhang,
Mrinmaya Sachan, Kaiping Peng. https://aclanthology.org/2023.acl-long.684/
其来源 DailyDialog 见 https://aclanthology.org/I17-1099/ 。语料采用
CC BY-NC-SA 4.0（https://creativecommons.org/licenses/by-nc-sa/4.0/）。
保留原句，提取完整对话前缀并映射角色。XDAILY_URL 和 XDAILY_SHA256 固定了原始文件。
"""

import hashlib
import random
import json
import re

from .data import ROOT
from .multitask_data import BAD, CJK, normalized, user_keys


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


def additional_daily_records(train_path, base_rows, blocked, tokenizer, per_task=10_000):
    """按原始文件、行和轮次追溯。先选择 MiniMind，再补充 XDailyDialog。"""
    available = per_task - sum(row["task"] == "日常交流" for row in base_rows)
    if available <= 0:
        return []
    existing = {user_keys(row["messages"])[-1] for row in base_rows}
    used_answers = {normalized(row["messages"][-1]["content"]) for row in base_rows if row["task"] == "日常交流"}
    rows = []
    with open(train_path, "rb") as source:
        for line_number, line in enumerate(source, 1):
            try:
                record = json.loads(line)
            except (ValueError, TypeError):
                continue
            for turn, messages in daily_pairs(record.get("messages")):
                keys = user_keys(messages)
                answer = normalized(messages[-1]["content"])
                if keys[-1] in existing or answer in used_answers or any(k in blocked for k in keys):
                    continue
                enc = tokenizer.encode_batch([m["content"] for m in messages], add_special_tokens=False)
                if 1 + 2 * len(messages) + sum(len(e.ids) for e in enc) > 512 or len(enc[-1].ids) > 160:
                    continue
                rows.append(dict(task="日常交流", messages=messages, source="minimind_daily",
                                 source_ref=f"line:{line_number}:assistant:{turn+1}"))
                existing.add(keys[-1])
                used_answers.add(answer)
                break
            if len(rows) == available:
                break
            if line_number % 500000 == 0:
                print(f"日常对话已扫描 {line_number:,} 行，选出 {len(rows):,} 条",flush=True)
    if len(rows) < available:
        rows.extend(xdaily_records(ROOT / "data/raw/xdailydialog_zh_train.txt", blocked, tokenizer,
                                     existing, used_answers, available - len(rows)))
    return [row for row in rows if ordinary_reply(row)]
