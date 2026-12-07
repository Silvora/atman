"""从 CrossWOZ 官方中文训练集选择依赖历史或更改已有要求的原始对话。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .multitask_data import ROOT, excluded_prompts, user_keys

DIGEST = "b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8"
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


def extract(path, tokenizer, blocked):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"data/raw/crosswoz_train.zip")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    tokenizer=Tokenizer.from_file(str(ROOT/"outputs/tokenizer/tokenizer.json"))
    rows=extract(args.source,tokenizer,excluded_prompts(ROOT))
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path=Path(tmp)/"rows.parquet"
        pq.write_table(pa.Table.from_pylist(rows),path,compression="zstd")
        path.replace(args.output)
    print(dict(Counter(r["task"] for r in rows)))


if __name__=="__main__":
    main()
