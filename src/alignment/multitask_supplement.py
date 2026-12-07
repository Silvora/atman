"""从固定的 BELLE 发布文件选取原始指令和原始助手回答，source_ref 为字节偏移。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .data import ROOT, load_sft_tokenizer

BELLE_SOURCE = ROOT / "data/raw/belle_train_2m_cn.jsonl"
BELLE_REPO = "https://www.modelscope.cn/datasets/AI-ModelScope/train_2M_CN"
BELLE_REVISION = "8385f175ef3bb809f545ef8de9c1a6ba5f65f983"
BELLE_URL = f"{BELLE_REPO}/resolve/{BELLE_REVISION}/train_2M_CN.jsonl"
BELLE_SHA256 = "71f0807082eb991d3ebab0cb67fe06df59841ba7501a452fe4bca051f0967a8b"
BELLE_TERMS = "上游将此数据及其衍生物限定于研究、非商业用途"
HAN = re.compile(r"[\u3400-\u9fff]")
LATIN = re.compile(r"\b[A-Za-z]{2,}\b")
NOISE = re.compile(r"<\||</?think|[\ufffd]|https?://|请(?:提供|输入).{0,8}(?:文本|更多信息)|作为(?:一个|一名)?(?:AI|人工智能)|\[(?:姓名|你的|插入|收件人)|^好的[，。].{0,4}请提供|很抱歉|您没有提供|我无法|无法确定|没有提供|不完整|省略号代替|自杀|炸药|枪支|恶意软件|毒品|下毒|恐怖袭击|杀人|入侵系统|破解密码|色情")
UNWANTED = re.compile(r"SQL|Python|JavaScript|函数|正则表达式|编程|程序|算法|伪代码|这段代码|诊断|临床|药物|股票|投资组合|总统|^作为一个|^假装你是",re.I)
REWRITE = re.compile(r"同义句|同义词的句子|改写|重写|润色|换.{0,4}(说法|表达方式)|修正.{0,5}(措辞|语法|句子|文本)|改[正善].{0,8}(语法|句子)|被动语态|主动语态")
SUMMARY = re.compile(r"概括|总结|摘要|标题|提炼.{0,4}(要点|观点)|归纳.{0,4}(要点|主旨)|中心思想|主要内容")
ADVICE = re.compile(r"(?:建议|办法|技巧|窍门|怎么做|怎样|如何|怎么才能|怎样才能|怎么[样能]|方法)")
EVERYDAY = re.compile(r"家人|朋友|邻居|同事|衣服|出门|收纳|时间管理|整理|自律|拖延|复习|学习|效率|情绪|压力|出游|旅行|相处|沟通|面试|工作|植物|家务|作息|锻炼|运动|写作|注意力|阅读|摄影|厨房|做饭|烹饪|家具|关系|室友|习惯|环保|垃圾|睡眠|聊天|见面|育儿|校园|孩子")
WRITE = re.compile(r"(?:创作|写出|写下|拟[写定]|写一|撰写|编写|设计|生成|构思|续写|起草|编一|写.{0,2}[封篇首段条]).{0,22}(?:文案|宣传语|标语|口号|描述|故事|对话|开头|结尾|邮件|信件|信|短信|段落|文章|日记|广告|句子|祝福|诗|短文|留言|致辞|邀请|介绍|回复|台词|对联|感言|欢迎词)")
READ = re.compile(r"(?:根据|阅读|从|结合|依据).{0,18}(?:下[面列]|给定|以下|材料|所给|段落|短文|文章|文本|对话|故事|描述).{0,40}(?:回答|哪些|为什么|原因|找出|说明|问题|分析|推断)|这段(?:话|文本|对话|文章).{0,15}(?:说明|表达|回答|表明|暗示|反映)|(?:材料|原文)[:：].{12,100}(?:问题|请问)")
MATH = re.compile(r"计算|求出|等于多少|一共|共计|总共|每人|平均分|乘积|还剩|总和|多少[元个米份小时分钟]|时速|折扣")
FIELD = re.compile(r"抽取|提取|找出.{0,8}(?:日期|时间|地点|人名|姓名|地名|金额|实体|关键[字词]|城市名)")


def split_instruction(q):
    """找出已有的材料；分割只用于分类，训练样本的文本保持原样。"""
    chunks = re.split(r'[\n“「："：]', q, maxsplit=1)
    return chunks[0], chunks[-1] if len(chunks) == 2 else ""


def classify(q, a):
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
    if supplied and (REWRITE.search(scan) or re.search(r"语气|礼貌|客气|委婉",scan)):
        if re.search(r"礼貌|客气|委婉",scan):
            return "礼貌改写"
        if REWRITE.search(scan) and len(HAN.findall(a))>=3:
            return "改写润色"
    if supplied and SUMMARY.search(scan):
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
    if len(re.findall(r"\d+",q))>=2 and MATH.search(q) and not re.search(r"文本[1-9]|文本一|段落[1-9]|列表.{0,3}索引|算术表达式的语法|计算机|判断|分类",q) and (MATH.search(scan) or re.search(r"(?:需要|可以|能|总共|还[有剩]).{0,12}(?:几|多少)|多少(?:元|个|小时|分钟)",body) or "数学" in scan) and re.search(r"\d",a) and not re.search(r"几何|导数|函数|概率|因式|方程组|矩阵|整数解|三角|质数|物理|设计|多项式",q):
        return "基础算术"
    if supplied and len(body)>=25 and READ.search(q[:240]) and re.search(r"回答|问题|说明|为何|为什么|理解|表明|暗示|推断|反映|作者|主人公|哪[个人种些]|找出",q):
        return "阅读理解"
    if WRITE.search(scan) and len(a)>=6 and not re.search(r"以下是.{0,8}(?:步骤|指南)|可以考虑以下|可参考以下|可以从以下",a[:40]):
        return "写作与表达"
    if ADVICE.search(scan) and EVERYDAY.search(scan) and not re.search(r"生成.{0,5}(?:数据|模型)|翻译|分类|写一段[对故]|确定|选出|给定|短语|改写|提出修改|文本|文章|单词|审阅|做出回应|假设你是.{0,8}机器人",scan):
        return "实用建议"


def belle_candidates(path, blocked, tokenizer, limit=10800):
    """扫描所有原始行，为每类至多留 limit 个完整对话。所有偏移均指固定 JSONL 字节。"""
    from .multitask_data import normalized
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest()!=BELLE_SHA256:
            raise ValueError(f"BELLE 原始文件 SHA-256 不符：{path}")
    used = set()
    counts = Counter()
    with path.open("rb") as f:
        offset = 0
        for line in f:
            start, offset = offset, offset + len(line)
            r = json.loads(line)
            question = r["instruction"]
            if r["input"]:
                question = question + "\n" + r["input"]
            answer = r["output"]
            q,a = question.strip(),answer.strip()
            if (not q or not a or len(q)+len(a)>1200 or len(a)>420
                    or not HAN.search(q) or NOISE.search(q) or NOISE.search(a) or UNWANTED.search(q)
                    or q==a or len(a)>16 and a.count(a[:12])>=3):
                continue
            task = classify(q, a)
            if not task or counts[task]>=limit:
                continue
            key=normalized(q)
            if key in blocked or key in used or not key:
                continue
            enc=tokenizer.encode_batch([question,answer],add_special_tokens=False)
            if len(enc[1].ids)>192 or sum(len(x.ids) for x in enc)+5>512:
                continue
            used.add(key)
            counts[task]+=1
            yield {"task":task, "source":"belle_train_2m_cn","source_ref":str(start),
                   "messages":[{"role":"user","content":question}, {"role":"assistant","content":answer}]}


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .multitask_data import excluded_prompts
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BELLE_SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10800)
    args = parser.parse_args()
    tok, _ = load_sft_tokenizer(ROOT/"outputs/tokenizer/tokenizer.json")
    rows=list(belle_candidates(args.input, excluded_prompts(ROOT), tok, args.limit))
    tmp=args.output.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows),tmp,compression="zstd")
    tmp.replace(args.output)
    print(dict(Counter(r["task"] for r in rows)),flush=True)


if __name__ == "__main__":
    main()
