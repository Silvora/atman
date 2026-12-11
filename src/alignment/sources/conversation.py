"""从公开训练文件提取完整对话和专项任务候选。"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import pyarrow.parquet as pq

from ..data import _conversation, load_sft_tokenizer
from .dialogue import daily_pairs, keep_original, ordinary_reply, xdaily_records
from ..sft.multitask import BAD, BAD_ANSWER, CJK, END, ROOT, natural_candidate, normalized, user_keys


# 翻译、摘要与改写候选

TRANS = re.compile(r"翻[译譯]|[译譯]成|[译譯][为為]|英译中|中译英|英[文语]怎么[说写]|用英[文语].{0,5}[表达说]|译为")
SUMMARY = re.compile(r"概括|概述|提炼.{0,6}(?:要点|观点|大意|主旨)|摘要|总结|标题|主旨大意|归纳.{0,6}要点")
REWRITE = re.compile(r"润色|改写|重写|重新组织.{0,8}句子|扩写|缩写|换个说法|换一种.{0,3}(表达|说法)|语病|修改.{0,6}(句子|措辞|语气)|改成.{0,6}(语气|说法)|同义.{0,5}(句|转换)|变得.{0,5}(礼貌|简洁|正式)")
NOISE = re.compile(r"翻译如下|好的，?请提供|作为一[个名]AI|作为人[工类]|我[的曾](?:父母|家人|孩提)|作为一[个名].{0,8}(?=医生|律师)|仅供参考|你提供的内容不足|无法回答|未提供|文中未提及|请提供|\[.{0,10}(?:姓名|插入|联系方式)\]|抱歉.{0,8}无法|^解析[：:]")
ENG = re.compile(r"[A-Za-z]{2,}")
UNSUITABLE = re.compile(
    r"无法.{0,8}(实时|访问|查询|搜索|联网)|实时.{0,4}(新闻|天气|数据)|最新.{0,5}(新闻|天气)|"
    r"现在.{0,7}(天气|几点)|当前时间|联网|搜索引擎|股票|股价|习近平|总统|"
    r"药|癌|症|妊娠|疾病|临床|医生|兽医|治疗|互联网搜索|约束正确答案|"
    r"你.{0,5}(吃了什么|去过哪里|有没有想过)|我.{0,2}(吃了|去过|出生在|朋友叫|童年|曾经)|"
    r"拒绝回答|没有这个能力|无法获取|无法实时|请(?:提供|发送).{0,8}(原文|文章|内容|文本)|"
    r"以下(?:只是|仅为).{0,5}示例|(?i:as an AI|lorem ipsum)|[\uac00-\ud7af\u3040-\u30ff]"
)


def specialized(messages):
    """辨认带有原文的翻译、润色与概括指令；要求有相应输出和足够的输入内容。"""
    q = messages[-2]["content"]
    flags = [(t, p) for t, p in (("翻译", TRANS), ("改写润色", REWRITE), ("摘要与标题", SUMMARY)) if p.search(q)]
    if not flags:
        return None
    task = flags[0][0]
    # 跨轮取靠近末问的完整对话。旧上下文中的题材不决定本轮标签。
    texts = [m["content"].strip() for m in messages]
    a = texts[-1]
    if (len(q) < 8 or len(a) < 2 or len(a) > 420 or sum(map(len, texts)) > 1400 or
            any(BAD.search(t) for t in texts) or BAD_ANSWER.search(a) or NOISE.search(a) or
            not all(texts) or not END.search(a) and task != "摘要与标题"):
        return None
    material = q if len(messages) == 2 else "\n".join(texts[-4:-1])
    if task == "翻译":
        if not (len(ENG.findall(a)) >= 2 and len(CJK.findall(material)) >= 6 or
                len(ENG.findall(material)) >= 2 and len(CJK.findall(a)) >= 4):
            return None
        if len(material) < 16 or (len(messages) == 2 and not
                re.search(r'[“「："\n：]|[A-Za-z]{2,} [A-Za-z]{2,}|。.{2,8}译', q)):
            return None
    elif (len(CJK.findall(material)) < (35 if task == "摘要与标题" else 14)
          or len(CJK.findall(a)) < 3 or not re.search('[“「："\\n，。:]', material)):
        return None
    if normalized(q) == normalized(a):
        return None
    return task, messages


def eligible_dialogue(messages, *, full_history=False):
    if not isinstance(messages, list) or len(messages) < 2 or any(m.get("role") not in ("user", "assistant") or m.get("tool_calls") for m in messages):
        return None
    turns = messages if full_history else messages[:6]
    if len(turns) % 2 or any(m["role"] != ("user", "assistant")[i%2] for i, m in enumerate(turns)):
        return None
    q, a = turns[-2]["content"], turns[-1]["content"]
    if (not q or not a or not CJK.search(q) or NOISE.search(a)
            or any(UNSUITABLE.search(m["content"]) for m in turns)):
        return None
    if not TRANS.search(q) and re.search(r"[A-Za-z]{3,}", a) and not re.search(r"[A-Za-z]{3,}", q):
        return None
    if len(turns) == 2 and re.search(r"这篇文章|所给文章|这段文本|这段话|上述.{0,4}文章|以下(?:的)?(?:句子|段落|文章|文本|对话|原文)", q):
        if not re.search(r"[：:\n“「].{6,}", q, re.S):
            return None
    if len(turns) > 2 and re.search(r"如下|以下|这篇文章|所给文章|这段文本|这段话", q):
        if max(len(m["content"]) for m in turns[:-2] if m["role"] == "user") < 20 and not re.search(r"[：:\n“「].{6,}", q, re.S):
            return None
    if any(p.search(q) for p in (TRANS, REWRITE, SUMMARY)):
        return specialized(turns)
    if len(q) < 6:
        return None
    return natural_candidate(turns, full_history=full_history)


def _tinybrain_candidates(path, *, additional_histories=False):
    """仅使用通用 SFT 的训练分区。保留原始行号、来源名和许可标签。"""
    pf = pq.ParquetFile(path)
    row_index = 0
    for batch in pf.iter_batches(batch_size=512, columns=["messages", "source", "license"]):
        for sample in batch.to_pylist():
            row_index += 1
            source = sample["source"]
            if source in {"opc_sft", "toolace", "numina_cot", "自我认知（自制）"}:
                continue
            turns, reason = _conversation(sample["messages"])
            if reason:
                continue
            packed = json.dumps(turns, ensure_ascii=False, separators=(",", ":")).encode()
            digest = hashlib.sha256(packed).digest()
            if int.from_bytes(digest[:8], "big") < 2**64 * 2 // 100:
                continue
            messages = [{"role": role, "content": content} for role, content in turns]
            if additional_histories:
                # 与旧扫描的单个前缀互补。包含真实原文从开头到本次回答的所有轮次。
                prefixes = (messages[:end] for end in range(2, len(messages) + 1, 2)
                            if end != min(len(messages), 6))
            else:
                prefixes = (messages,)
            for prefix in prefixes:
                selected = eligible_dialogue(prefix, full_history=additional_histories)
                if not selected:
                    continue
                task, selected_messages = selected
                if source == "文学（自制）":
                    # 主要是文言翻译；只取有明示任务、原文和现代汉语完整译文的记录。
                    q, a = selected_messages[-2]["content"], selected_messages[-1]["content"]
                    if not re.search(r"文言|古文|现代汉语", q) or not TRANS.search(q):
                        continue
                    if len(CJK.findall(q)) < 20 or not 12 <= len(a) <= 180:
                        continue
                    task = "翻译"
                reference = f"{row_index}:{source}:{sample['license']}"
                if additional_histories:
                    reference += f":turns:1-{len(prefix)}"
                yield task, selected_messages, reference


# 公开指令的任务分类与原始标签

BASIC_BAD = re.compile(r"<\||</?think|<tool|工具调用|tool_calls|枪|炸弹|自杀|性爱|性行为|黑客|药物|处方|诊断|治疗|\ufffd|实时天气|请提供.{0,6}(?:具体|原文|数据)|未提供.{0,5}(?:原文|数据)|作为(?:一个)?AI")
DIGIT = re.compile(r"\d+")
CHINESE = re.compile(r"[\u3400-\u9fff]")
MATH = re.compile(r"加上|相加|相减|相乘|相除|再减|再加|加法|减法|乘法|除法|总共|一共|平均分|还剩|剩下多少|共有多少|总价|总数|和是多少|求和|计算.{0,20}(?:结果|等于)|[0-9]\s*[-+×÷*/]\s*[0-9]")
CLASS = re.compile(r"分类|分为.{0,10}类|归类|属于哪.{0,3}类|判断.{0,5}(?:情感|态度|类别)|正面还是负面|积极还是消极")
MEMORY = re.compile(r"刚才|前面我|我之前|我刚刚|刚刚提|我们之前|还记得|最开始|还记不记得|刚.{0,4}提到|上一轮.{0,8}(?:说|哪|什么)")
MODIFY = re.compile(r"改为|改成|改写|精简|缩短|扩写|换个|换一种|更简短|更详细一些|调整一下|再简洁一点|再简单一点|修改一下|重写|润色")
NOTICE = re.compile(r"写.{0,12}(?:通知|公告|通告)|拟.{0,10}(?:通知|公告)|发布一.{0,6}通知|起草.{0,6}(?:通知|公告)|撰写.{0,6}(?:通知|公告)")
POLITE = re.compile(r"礼貌|客气|委婉|有礼|得体|更有礼貌")
ORDER = re.compile(r"(?:第[一二三四五六七八九十0-9]{1,3}(?:个|项|位|格|件|行)|从左(?:边)?[数至]|从前往后|倒数第).{0,26}(?:什么|哪|是|选|写|找)|(?:选择|找出|列出|给出).{0,10}第[一二三四五六七八九十0-9]+(?:个|项|位)")
NUMBER = re.compile(r"提取|抽取|找出|填写|识别|抄写|号码是|编号是|编码是|序号是|邮编是")
NUMBER_FIELD = re.compile(r"编号|号码|编码|序号|数字|数值|邮编|邮政编码|年份|年龄|数量|价格|百分比")
FIELDS = re.compile(r"(?:提取|抽取|找出|识别|填写|列出).{0,12}(?:名称|人名|实体|人物|地点|地名|日期|时间|地址|机构|名字|字段|关键词|关键字|组织)")
ENTITY = re.compile(r"(?:原定|原计划|原先|本来|起初).{2,80}(?:改为|调整为|改成|更正|更新为|改到)|(?:分别|依次).{0,12}(?:指谁|指的是什么人|对应哪|对应谁)|哪(?:个|位).{0,6}(?:负责|说过这句话|提到过)")
TRANSFORM = re.compile(r"翻译|译成|改写|转换语法|重写|判断.{0,8}类别")
FACT_SUMMARY = re.compile(r"概括|概述|总结|摘要|梳理.{0,6}要点|提炼.{0,6}(?:要点|主要内容)|归纳.{0,6}(?:要点|内容)")


def original_turns(source, row):
    if source == "minimind":
        ms = row["messages"]
        if len(ms) < 2 or len(ms) > 10 or ms[-1]["role"] != "assistant" or ms[-2]["role"] != "user":
            return None
        if any(m["role"] not in ("assistant", "user") or not m.get("content") for m in ms):
            return None
        if any(m["role"] != ("user", "assistant")[i % 2] for i, m in enumerate(ms)):
            return None
        return ms
    if source == "firefly":
        q,a = row["input"],row["target"]
    else:
        q,a = row["instruction"],row["output"]
        if row.get("input"):
            q = q + "\n" + row["input"]
    if not q or not a:
        return None
    return [{"role":"user","content":q},{"role":"assistant","content":a}]


def labeled_classifications(path):
    """逐行检查全部 Firefly 分类原题，要求金标出现在题中给定的选项里。"""
    kinds = {"SentimentAnalyze", "TextMatching", "NLI"}
    options = re.compile(r"^选项[:：]\s*([^\n]+)$", re.MULTILINE)
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = json.loads(line)
            if row["kind"] not in kinds:
                continue
            answer = row["target"].strip().removeprefix("答案：").strip()
            prompt = row["input"].strip()
            if len(prompt) > 1000 or BASIC_BAD.search(prompt):
                continue
            choices = options.search(prompt)
            instruction = prompt
            if choices:
                allowed = re.split(r"[，,、/\s]+", choices[1].strip("。"))
            elif row["kind"] == "TextMatching" and answer in ("相同", "不相同") and "相同" in prompt:
                allowed = ["相同", "不相同"]
                instruction += "\n选项：相同，不相同"
            else:
                continue
            if answer in allowed:
                yield {
                    "source": "firefly_classification", "source_ref": str(offset), "task": "信息分类",
                    "original_prompt": prompt,
                    "messages": [{"role": "user", "content": instruction + "\n只输出所选标签。"},
                                 {"role": "assistant", "content": answer}],
                }


def category(turns, kind):
    q, a = turns[-2]["content"], turns[-1]["content"]
    if not q or not a or len(q) > 1400 or len(a) > 530 or not CHINESE.search(q):
        return None
    if BASIC_BAD.search(q) or BASIC_BAD.search(a) or UNSUITABLE.search(a) or re.search(r"\[(?:某人|你的|某某|姓名|活动地点)",a):
        return None
    if kind in ("SentimentAnalyze", "NLI", "TextMatching") and len(a) < 40:
        return "信息分类"
    if kind == "NER" and not a.endswith("不存在实体") and ":" in a.replace("：",":"):
        return "字段提取"
    if kind == "Summary" and len(q) > 65 and len(a) < len(q):
        return "信息摘要"
    if kind == "TextCorrection" and a.strip() != q.strip():
        return "改写润色"
    if kind == "ProductDesc":
        return "写作与表达"
    if "json" in q.lower():
        raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", a, flags=re.I)
        try:
            obj = json.loads(raw)
        except ValueError:
            return None
        if isinstance(obj, (dict,list)) and obj:
            return "JSON结构化"
    history = "\n".join(m["content"] for m in turns[:-2])
    if len(turns) > 2 and MODIFY.search(q) and len(q) < 105 and re.search(r"刚才|上述|上面|之前|前面|刚刚|上一|原文|这个|这篇|这段|再",q) and not re.search(r"[：:\n].{12}", q, re.S):
        return "多轮修改"
    if (len(turns) > 2 and MEMORY.search(q) and len(a) <= 100
            and re.search(r"什么|哪[个里些天一位]|谁|多少|还记得",q)
            and not FACT_SUMMARY.search(q) and not re.search(r"写一|列出|提取|抽取",q)
            and any(piece in history for piece in re.findall(r"[\u3400-\u9fff]{2,6}|[0-9]{2,}", a))):
        return "多轮记忆"
    if NOTICE.search(q):
        return "通知写作"
    if (re.search(r"(改|换|表达|重写|说得|变得).{0,20}(?:礼貌|客气|委婉)|(?:礼貌|客气|委婉).{0,12}(?:方式|语气|措辞).{0,8}(?:改|重写|说|表达)",q)
            and len(a) < 180):
        return "礼貌改写"
    if (ORDER.search(q) and re.search(r"列表|清单|序列|依次|顺序|排序|\[",q)
            and not FACT_SUMMARY.search(q) and len(a) <= 45 and not re.search(r"规律|推断|预测下一",q)):
        return "顺序读取"
    if NUMBER.search(q) and NUMBER_FIELD.search(q) and DIGIT.search(a) and all(d in q for d in DIGIT.findall(a)) and len(a) < 35 and not re.search(r"规律|最大|最小|预测|推断|前\d|总[共和]",q):
        return "号码提取"
    if ENTITY.search(q) and re.search(r"分别|起初|原定|原先|原计划|原来|更正|两人|两者",q) and not TRANSFORM.search(q) and len(a) < 120:
        return "信息更新与实体辨别"
    if (len(DIGIT.findall(q))>=2 and DIGIT.search(a) and MATH.search(q) and
            not re.search(r"编程|函数|代码|导数|矩阵|方程组|积分|证明",q)):
        return "基础算术"
    if CLASS.search(q) and len(a)<60:
        return "信息分类"
    if FIELDS.search(q) and len(a)<170 and len(q)>30:
        return "字段提取"
    if FACT_SUMMARY.search(q) and len(q)>90 and re.search(r"[：:\n“]", q) and 8 <= len(a) < len(q):
        return "信息摘要"
    return None


# BELLE 指令分类

HAN = re.compile(r"[\u3400-\u9fff]")
LATIN = re.compile(r"\b[A-Za-z]{2,}\b")
BELLE_NOISE = re.compile(r"<\||</?think|[\ufffd]|https?://|请(?:提供|输入).{0,8}(?:文本|更多信息)|作为(?:一个|一名)?(?:AI|人工智能)|\[(?:姓名|你的|插入|收件人)|^好的[，。].{0,4}请提供|很抱歉|您没有提供|我无法|无法确定|没有提供|不完整|省略号代替|自杀|炸药|枪支|恶意软件|毒品|下毒|恐怖袭击|杀人|入侵系统|破解密码|色情")
UNWANTED = re.compile(r"SQL|Python|JavaScript|函数|正则表达式|编程|程序|算法|伪代码|这段代码|诊断|临床|药物|股票|投资组合|总统|^作为一个|^假装你是",re.I)
BELLE_REWRITE = re.compile(r"同义句|同义词的句子|改写|重写|润色|换.{0,4}(说法|表达方式)|修正.{0,5}(措辞|语法|句子|文本)|改[正善].{0,8}(语法|句子)|被动语态|主动语态")
BELLE_SUMMARY = re.compile(r"概括|总结|摘要|标题|提炼.{0,4}(要点|观点)|归纳.{0,4}(要点|主旨)|中心思想|主要内容")
ADVICE = re.compile(r"(?:建议|办法|技巧|窍门|怎么做|怎样|如何|怎么才能|怎样才能|怎么[样能]|方法)")
EVERYDAY = re.compile(r"家人|朋友|邻居|同事|衣服|出门|收纳|时间管理|整理|自律|拖延|复习|学习|效率|情绪|压力|出游|旅行|相处|沟通|面试|工作|植物|家务|作息|锻炼|运动|写作|注意力|阅读|摄影|厨房|做饭|烹饪|家具|关系|室友|习惯|环保|垃圾|睡眠|聊天|见面|育儿|校园|孩子")
WRITE = re.compile(r"(?:创作|写出|写下|拟[写定]|写一|撰写|编写|设计|生成|构思|续写|起草|编一|写.{0,2}[封篇首段条]).{0,22}(?:文案|宣传语|标语|口号|描述|故事|对话|开头|结尾|邮件|信件|信|短信|段落|文章|日记|广告|句子|祝福|诗|短文|留言|致辞|邀请|介绍|回复|台词|对联|感言|欢迎词)")
READ = re.compile(r"(?:根据|阅读|从|结合|依据).{0,18}(?:下[面列]|给定|以下|材料|所给|段落|短文|文章|文本|对话|故事|描述).{0,40}(?:回答|哪些|为什么|原因|找出|说明|问题|分析|推断)|这段(?:话|文本|对话|文章).{0,15}(?:说明|表达|回答|表明|暗示|反映)|(?:材料|原文)[:：].{12,100}(?:问题|请问)")
BELLE_MATH = re.compile(r"计算|求出|等于多少|一共|共计|总共|每人|平均分|乘积|还剩|总和|多少[元个米份小时分钟]|时速|折扣")
FIELD = re.compile(r"抽取|提取|找出.{0,8}(?:日期|时间|地点|人名|姓名|地名|金额|实体|关键[字词]|城市名)")


def split_instruction(q):
    """找出已有的材料；分割只用于分类，训练样本的文本保持原样。"""
    chunks = re.split(r'[\n“「："：]', q, maxsplit=1)
    return chunks[0], chunks[-1] if len(chunks) == 2 else ""


def classify_belle(q, a):
    head, body = split_instruction(q)
    scan = head[:240]
    supplied = len(body.strip()) >= 12
    if "JSON" in scan.upper():
        try:
            decoded = json.loads(a)
        except ValueError:
            return
        if isinstance(decoded, (list,dict)):
            return "JSON结构化"
    if re.search(r"翻译|译成|译为|翻成|英译中|中译英",scan):
        english = re.search(r"英语|英文|英译|中译英", scan)
        if english and not re.search(r"法语|法文|德语|西班牙|意大利语|日语|韩语|俄语", scan) and (
            len(LATIN.findall(body or q)) >= 2 and len(HAN.findall(a))>=3 or
            len(LATIN.findall(a)) >= 2 and len(HAN.findall(body or q)) >= 4
        ):
            return "翻译"
        return
    if not HAN.search(a) and not re.fullmatch(r'[\d.,%，：:％-]+', a.strip()):
        return
    if re.search(r"通知|公告|通告",scan) and re.search(r"写|起草|拟|生成|告知",scan):
        if len(a)>10:
            return "通知写作"
    if supplied and (BELLE_REWRITE.search(scan) or re.search(r"语气|礼貌|客气|委婉",scan)):
        if re.search(r"礼貌|客气|委婉",scan):
            return "礼貌改写"
        if BELLE_REWRITE.search(scan) and len(HAN.findall(a))>=3:
            return "改写润色"
    if supplied and BELLE_SUMMARY.search(scan):
        if re.search(r"摘要|概括|归纳|总结|提炼",scan) and re.search(r"通知|记录|安排|便签|会议|计划|留言|事项|关键信息|公告|邮件|简报", scan) and "标题" not in scan:
            return "信息摘要"
        return "摘要与标题"
    if FIELD.search(scan) and supplied:
        if re.search(r"号码|编号|邮编|邮政编码",scan) and re.fullmatch(r"[\d-]+",a.strip()):
            return "号码提取"
        return "字段提取"
    if (re.search(r"按.{0,8}顺序|从左到右|列表|清单|序列",scan) and re.search(r"(?:列出|提取|返回|找出|选择|输出|确定|是什么|取出).{0,12}第.{1,3}(?:个|项|位)|第.{1,3}(?:个|项|位).{0,8}(是什么|在哪里)",scan) and not re.search(r"替换|排序|插入|添加|移除|升序|降序|选项|多个",q)):
        return "顺序读取"
    if re.search(r"分类|分到哪|属于哪.{0,3}类|分配.{0,3}标签|判断.{0,6}(?:情感|情绪|类别|分类)|正面还是负面|积极还是消极",scan) and supplied and len(a)<=65:
        return "信息分类"
    if len(re.findall(r"\d+",q))>=2 and BELLE_MATH.search(q) and not re.search(r"文本[1-9]|文本一|段落[1-9]|列表.{0,3}索引|算术表达式的语法|计算机|判断|分类",q) and (BELLE_MATH.search(scan) or re.search(r"(?:需要|可以|能|总共|还[有剩]).{0,12}(?:几|多少)|多少(?:元|个|小时|分钟)",body) or "数学" in scan) and re.search(r"\d",a) and not re.search(r"几何|导数|函数|概率|因式|方程组|矩阵|整数解|三角|质数|物理|设计|多项式",q):
        return "基础算术"
    if supplied and len(body)>=25 and READ.search(q[:240]) and re.search(r"回答|问题|说明|为何|为什么|理解|表明|暗示|推断|反映|作者|主人公|哪[个人种些]|找出",q):
        return "阅读理解"
    if WRITE.search(scan) and len(a)>=6 and not re.search(r"以下是.{0,8}(?:步骤|指南)|可以考虑以下|可参考以下|可以从以下",a[:40]):
        return "写作与表达"
    if ADVICE.search(scan) and EVERYDAY.search(scan) and not re.search(r"生成.{0,5}(?:数据|模型)|翻译|分类|写一段[对故]|确定|选出|给定|短语|改写|提出修改|文本|文章|单词|审阅|做出回应|假设你是.{0,8}机器人",scan):
        return "实用建议"


# CrossWOZ 多轮候选

CROSSWOZ_SHA256 = "b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8"
ANAPHORA = re.compile(r"哪个|哪一[家个]|哪家|哪几|哪[些里的]|之前|刚才|先前|上[面次]|刚提|您说|你说|上一个|前面|叫什么|分别|这几|这两|那几")
REVISE = re.compile(r"换(?:个|一[个家下]|成|为|另外)|改(?:成|为|一下)|重(?:选|新推荐)|还有别的|不要.{1,8}(?:了|换)|好吧.{0,7}(?:那就|放宽)|那就不(?:限|要求)")
SELECT_ORDINAL = re.compile(r"第一(?:家|个)|第二(?:家|个)|前者|后者|最后一个|最后一家")


def annotated_values(msg):
    return {(domain, slot, value) for intent, domain, slot, value in msg["dialog_act"]
            if intent in ("Inform", "Recommend") and isinstance(value, str) and value not in ("", "none", "无")}


def categorize(messages, index):
    question, reply = messages[index - 1:index + 1]
    q, a = question["content"], reply["content"]
    past = messages[:index - 1]
    past_text = "\n".join(m["content"] for m in past)
    if past[-1]["content"].find("抱歉") >= 0 and a in ("好的。", "没有。"):
        return None
    old_names = {v for m in past for _,slot,v in annotated_values(m) if slot == "名称" and v in m["content"] and len(v) >= 2}
    answer_slots = {(s,v) for _,s,v in annotated_values(reply) if len(v) >= 2 and v in a}
    if not answer_slots:
        return None
    if SELECT_ORDINAL.search(q) and len(old_names) >= 2 and any(v in old_names for _,v in answer_slots):
        return "顺序读取"
    if REVISE.search(q) and any(m["role"] == "sys" for m in past):
        if re.search(r"推荐|换|别的|改",q) and any(slot == "名称" for slot,_ in answer_slots):
            return "多轮修改"
    if ANAPHORA.search(q) and re.search(r"哪|谁|几|多少|什么|是不是|对吗|是吗|再说",q):
        if all(v in past_text for _,v in answer_slots) and any(v not in q for _,v in answer_slots):
            return "多轮记忆"
        if len(old_names) >= 2 and any(v in old_names for _,v in answer_slots) and re.search(r"哪[家具个]|哪一|分别|这[几两]",q):
            return "信息更新与实体辨别"
    return None


def crosswoz_rows(path, tokenizer, blocked):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CROSSWOZ_SHA256:
            raise ValueError("CrossWOZ 训练集文件摘要不匹配")
    with ZipFile(path) as archive:
        with archive.open("train.json") as stream:
            data = json.load(stream)
    rows = []
    used = set()
    for dialog_id, dialog in data.items():
        messages = dialog["messages"]
        if any(m["role"] != ("usr","sys")[i % 2] for i,m in enumerate(messages)):
            continue
        for i in range(3,len(messages),2):
            task = categorize(messages,i)
            if not task:
                continue
            turns=[{"role": ("user","assistant")[j % 2], "content":m["content"]} for j,m in enumerate(messages[:i+1])]
            keys=tuple(user_keys(turns))
            if keys in used or any(k in blocked for k in keys):
                continue
            enc=tokenizer.encode_batch([m["content"] for m in turns],add_special_tokens=False)
            if 1+2*len(turns)+sum(len(e.ids) for e in enc)>512 or len(enc[-1].ids)>192:
                continue
            used.add(keys)
            rows.append(dict(task=task,messages=turns,source="crosswoz",source_ref=f"{dialog_id}:{i}"))
    return rows


# 全量扫描与完整历史

# 这些旧的关键词分类曾混入错标，成品使用专门的标注适配器生成这些任务。
ANNOTATED_TASKS = {"JSON结构化", "字段提取", "基础算术", "顺序读取", "号码提取", "信息分类",
                   "阅读理解", "其他中文问答"}


def _record(task, source, ref, messages):
    return {"task": task, "source": source, "source_ref": str(ref), "messages": messages}


def _legacy_json(source, offset, datum):
    """为一个上游训练记录应用原有的分类、来源质量规则。最终合并统一去重。"""
    if source == "additional_history":
        yield from _minimind_histories(offset, datum["messages"])
        return
    messages = original_turns(source, datum)
    if messages and sum(len(m["content"]) for m in messages) <= 1550:
        task = category(messages, datum.get("kind", ""))
        if task and task not in ANNOTATED_TASKS:
            yield _record(task, source, offset, messages), 1, 192
    if source == "minimind":
        turns = datum["messages"]
        # 旧的人工作业仅将一份有偏移索引的集合送入 natural_candidate。
        # 现在直接在每一行复用它和开放任务的筛选规则。
        for check in (eligible_dialogue, natural_candidate):
            selected = check(turns)
            if selected and selected[0] not in ANNOTATED_TASKS:
                task, chosen = selected
                yield _record(task, source, offset, chosen), 1, 512
        for i, chosen in daily_pairs(turns):
            row = _record("日常交流", "minimind_daily", f"byte:{offset}:assistant:{i+1}", chosen)
            if ordinary_reply(row):
                yield row, 1, 160
    elif source == "belle_train_2m_cn" and messages:
        q, a = (m["content"].strip() for m in messages)
        if (len(q) + len(a) > 1200 or len(a) > 420 or not HAN.search(q)
                or BELLE_NOISE.search(q) or BELLE_NOISE.search(a) or UNWANTED.search(q)
                or q == a or len(a) > 16 and a.count(a[:12]) >= 3):
            return
        task = classify_belle(q, a)
        if task and task not in ANNOTATED_TASKS:
            yield _record(task, source, offset, messages), 1, 192


def _block(job):
    source, path, start, stop = job
    records = []
    with path.open("rb") as stream:
        if start:
            stream.seek(start - 1)
            if stream.read(1) != b"\n":
                stream.readline()
        while (offset := stream.tell()) < stop:
            line = stream.readline()
            if not line:
                break
            records.extend(_legacy_json(source, offset, json.loads(line)))
    return records


def _json_candidates(paths, workers):
    size = 4 * 1024 * 1024
    jobs = ((source, path, start, start + size) for source, path in paths
            for start in range(0, path.stat().st_size, size))
    if workers == 1:
        for job in jobs:
            yield from _block(job)
        return
    # 只预取有限数量的块；消费顺序与文件顺序一致。
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(_block, job) for job in islice(jobs, workers * 2))
        while pending:
            yield from pending.popleft().result()
            job = next(jobs, None)
            if job:
                pending.append(pool.submit(_block, job))


def _checked(candidates, tokenizer):
    candidates = iter(candidates)
    while chunk := list(islice(candidates, 256)):
        answers = tokenizer.encode_batch([r["messages"][-1]["content"] for r, _, _ in chunk],
                                         add_special_tokens=False)
        for (row, low, high), answer in zip(chunk, answers):
            if low <= len(answer.ids) <= high:
                yield row


def legacy_pools(raw: Path, train: Path, *, workers=None):
    workers = min(12, os.cpu_count() or 1) if workers is None else workers
    tokenizer, _ = load_sft_tokenizer(ROOT / "outputs/tokenizer/tokenizer.json")
    paths = [("minimind", train), ("belle_train_2m_cn", raw / "belle_train_2m_cn.jsonl"),
             ("firefly", raw / "firefly-train-1.1M.jsonl")]
    yield keep_original(_checked(_json_candidates(paths, workers), tokenizer))
    tinybrain = ((_record(task, "tinybrain_sft_train", ref, turns), 3, 192)
                 for task, turns, ref in _tinybrain_candidates(raw / "sft_small.parquet")
                 if task not in ANNOTATED_TASKS)
    yield keep_original(_checked(tinybrain, tokenizer))
    daily = xdaily_records(raw / "xdailydialog_zh_train.txt", set(), tokenizer, set(), set(), None)
    yield (r for r in daily if ordinary_reply(r))
    yield (r for r in crosswoz_rows(raw / "crosswoz_train.zip", tokenizer, set()) if r["task"] not in ANNOTATED_TASKS)
    yield additional_history_rows(raw, train, workers=workers)


def _minimind_histories(offset, turns):
    """一个真实的助手轮次对应一个带完整前文的训练目标。"""
    end_of_dialogue = len(turns)
    if end_of_dialogue <= 2 or any(m["role"] != ("user", "assistant")[i % 2] or m.get("tool_calls")
                                   or not m.get("content") for i, m in enumerate(turns)):
        return
    chars = 0
    for end in range(2, end_of_dialogue + 1, 2):
        chars += len(turns[end - 2]["content"]) + len(turns[end - 1]["content"])
        # 所有一般文本任务的原有质量门槛均在 1,550 个字符以内。
        if chars > 1550:
            break
        prefix = turns[:end]
        reference = f"byte:{offset}:turns:1-{end}"
        if end != end_of_dialogue or end_of_dialogue > 10:
            task = category(prefix, "")
            if task and task not in ANNOTATED_TASKS:
                yield _record(task, "minimind", reference, prefix), 1, 192
        if end != min(end_of_dialogue, 6):
            selected = eligible_dialogue(prefix, full_history=True)
            if selected and selected[0] not in ANNOTATED_TASKS:
                yield _record(selected[0], "minimind", reference, prefix), 1, 512
        natural_end = 4 if end_of_dialogue > 6 else end_of_dialogue
        if end != natural_end and chars <= 1100:
            selected = natural_candidate(prefix, full_history=True)
            if selected and selected[0] not in ANNOTATED_TASKS:
                yield _record(selected[0], "minimind", reference, prefix), 1, 512
    if end_of_dialogue > 8:
        for position, prefix in daily_pairs(turns, full_history=True):
            if position < 8 and end_of_dialogue <= 32:
                continue
            row = _record("日常交流", "minimind_daily", f"byte:{offset}:assistant:{position+1}", prefix)
            if ordinary_reply(row):
                yield row, 1, 160


def additional_history_rows(raw: Path, train: Path, *, workers=None):
    """保留此前单前缀扫描未尝试的原生对话轮次，最终按同样的 512 token 条件筛选。"""
    workers = min(12, os.cpu_count() or 1) if workers is None else workers
    tokenizer, _ = load_sft_tokenizer(ROOT / "outputs/tokenizer/tokenizer.json")
    candidates = _json_candidates([("additional_history", train)], workers)
    yield from keep_original(_checked(candidates, tokenizer))
    tiny = ((_record(task, "tinybrain_sft_train", ref, turns), 3, 192)
            for task, turns, ref in _tinybrain_candidates(raw / "sft_small.parquet", additional_histories=True)
            if task not in ANNOTATED_TASKS)
    yield from keep_original(_checked(tiny, tokenizer))
    daily = xdaily_records(raw / "xdailydialog_zh_train.txt", set(), tokenizer, set(), set(), None, later_turns=True)
    yield from (r for r in daily if ordinary_reply(r))
