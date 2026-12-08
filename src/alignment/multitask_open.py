"""从本机 MiniMind 训练集确定性分块读取，按实际问答内容扩充开放任务。"""
import argparse
from collections import Counter
import json
import multiprocessing as mp
import hashlib
from pathlib import Path
import random
import re
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .data import _conversation
from .multitask_data import (BAD, BAD_ANSWER, CJK, END, ROOT, SEED,
                             excluded_prompts, natural_candidate, normalized, user_keys)

TASKS = ("翻译", "摘要与标题", "改写润色", "写作与表达", "实用建议",
         "知识解释", "阅读理解", "多轮交流", "其他中文问答")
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
BLOCK_BYTES = 2 * 1024 * 1024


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


def _scan_block(args):
    path, start, block_size = args
    results = []
    with path.open('rb') as stream:
        if start:
            stream.seek(start - 1)
            if stream.read(1) != b'\n':
                stream.readline()
        while (offset := stream.tell()) < start + block_size:
            line = stream.readline()
            if not line:
                break
            candidate = eligible_dialogue(json.loads(line)['messages'])
            if candidate:
                task, turns = candidate
                results.append((offset, task, turns))
    return results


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


def additional_open_records(train_path, base_rows, blocked, tokenizer, per_task=10000, workers=12,
                            tinybrain_path=ROOT / "data/raw/sft_small.parquet"):
    """按固定文件块顺序筛选；进程数不会影响抽样次序。"""
    counts = Counter(row["task"] for row in base_rows)
    seen = {tuple(user_keys(row["messages"])) for row in base_rows}
    last_questions = {user_keys(row["messages"])[-1] for row in base_rows}
    extra = []

    def add(task, turns, source, source_ref):
        if counts[task] >= per_task:
            return False
        keys = tuple(user_keys(turns))
        if keys in seen or keys[-1] in last_questions or any(k in blocked for k in keys):
            return False
        encodings = tokenizer.encode_batch([m["content"] for m in turns], add_special_tokens=False)
        num_tokens = 1 + 2 * len(turns) + sum(len(e.ids) for e in encodings)
        if num_tokens > 512 or not 3 <= len(encodings[-1].ids) <= 192:
            return False
        extra.append(dict(messages=turns, task=task, source=source, source_ref=str(source_ref)))
        counts[task] += 1
        seen.add(keys)
        last_questions.add(keys[-1])
        return True

    train_path = Path(train_path)
    starts = list(range(0, train_path.stat().st_size, BLOCK_BYTES))
    random.Random(SEED + 29).shuffle(starts)
    work = ((train_path, start, BLOCK_BYTES) for start in starts)
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    with mp.get_context(method).Pool(workers) as pool:
        for index, candidates in enumerate(pool.imap(_scan_block, work)):
            for offset, task, turns in candidates:
                add(task, turns, "minimind", offset)
            if (index + 1) % 500 == 0:
                print(f"MiniMind {index + 1}/{len(starts)} 块", {t:counts[t] for t in TASKS}, flush=True)
            if all(counts[t] >= per_task for t in TASKS):
                break

    # 被用过的通用训练数据是重采样。单独标记来源，并限制文言文翻译占比。
    classical_count = 0
    for task, turns, reference in _tinybrain_candidates(tinybrain_path):
        classical = ":文学（自制）:" in reference
        if classical and classical_count >= per_task // 8:
            continue
        if add(task, turns, "tinybrain_sft_train", reference) and classical:
            classical_count += 1
    return extra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=ROOT/'data/raw/sft_multitask_zh.parquet')
    p.add_argument('--train', type=Path, default=ROOT/'data/processed/minimind/train.jsonl')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--target-per-task', type=int, default=10000)
    p.add_argument('--workers', type=int, default=12)
    args=p.parse_args()
    base = pq.read_table(args.base).to_pylist()
    tok = Tokenizer.from_file(str(ROOT/'outputs/tokenizer/tokenizer.json'))
    rows = additional_open_records(args.train, base, excluded_prompts(ROOT), tok, args.target_per_task, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out=Path(tmp)/'candidate.parquet'
        pq.write_table(pa.Table.from_pylist(rows), out, compression='zstd')
        out.replace(args.output)
    print(dict(Counter(r['task'] for r in rows)), flush=True)


if __name__ == '__main__':
    main()
