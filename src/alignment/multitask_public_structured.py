"""从上游现成的指令和参考回答筛选结构化任务，按文件字节偏移保留出处。"""
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import re
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .multitask_data import ROOT, excluded_prompts, user_keys
from .multitask_open import UNSUITABLE

FIREFLY_SHA256 = "31866264531f849b3eddd5a8bc51e6e611226425654188ac05c94fd283a658c7"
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


def _read_block(job):
    source,path,start,end=job
    hits = []
    with path.open("rb") as f:
        if start:
            f.seek(start-1)
            if f.read(1)!=b"\n":
                f.readline()
        while (offset:=f.tell())<end:
            line=f.readline()
            if not line:
                break
            row=json.loads(line)
            turns=original_turns(source,row)
            if not turns or sum(len(m["content"]) for m in turns)>1550:
                continue
            kind=row.get("kind","")
            task=category(turns,kind)
            if task:
                hits.append(dict(task=task,messages=turns,source=source,source_ref=str(offset)))
    return hits


def read_public_tasks(paths, blocked, tokenizer, quota=10200, workers=12):
    counts=Counter()
    used=set()
    rows=[]
    jobs=[]
    size=2*1024*1024
    for source,path in paths.items():
        jobs.extend((source,path,off,off+size) for off in range(0,path.stat().st_size,size))
    random.Random(73219).shuffle(jobs)
    with mp.Pool(workers) as pool:
        for hits in pool.imap(_read_block,jobs):
            for row in hits:
                task=row["task"]
                if counts[task]>=quota:
                    continue
                sig=tuple(user_keys(row["messages"]))
                if sig in used or any(s in blocked for s in sig):
                    continue
                enc=tokenizer.encode_batch([m["content"] for m in row["messages"]],add_special_tokens=False)
                if 1+2*len(enc)+sum(len(v.ids) for v in enc)>512 or len(enc[-1].ids)>192:
                    continue
                used.add(sig)
                rows.append(row)
                counts[task]+=1
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--minimind", type=Path)
    p.add_argument("--belle", type=Path)
    p.add_argument("--firefly", type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",default=12,type=int)
    args=p.parse_args()
    paths={s:getattr(args,s) for s in ("minimind","belle","firefly") if getattr(args,s)}
    if not paths:
        p.error("请指定一个公开数据文件")
    if args.firefly:
        with args.firefly.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=FIREFLY_SHA256:
                p.error("Firefly 文件校验未通过")
    tok=Tokenizer.from_file(str(ROOT/"outputs/tokenizer/tokenizer.json"))
    rows=read_public_tasks(paths,excluded_prompts(ROOT),tok,workers=args.workers)
    print(dict(Counter(r["task"] for r in rows)),flush=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path=Path(tmp)/"rows.parquet"
        pq.write_table(pa.Table.from_pylist(rows),path,compression="zstd")
        path.replace(args.output)


if __name__=="__main__":
    main()
