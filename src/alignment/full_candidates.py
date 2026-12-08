"""完整扫描初版专项用过的公开训练文件，保留可追溯的任务候选。"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
import os
from pathlib import Path

from . import multitask_supplement as belle
from .coverage_general import keep_original
from .data import load_sft_tokenizer
from .multitask_context import extract as crosswoz_rows
from .multitask_daily import daily_pairs, ordinary_reply, xdaily_records
from .multitask_data import ROOT, natural_candidate
from .multitask_open import _tinybrain_candidates, eligible_dialogue
from .multitask_public_structured import category, original_turns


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
        if (len(q) + len(a) > 1200 or len(a) > 420 or not belle.HAN.search(q)
                or belle.NOISE.search(q) or belle.NOISE.search(a) or belle.UNWANTED.search(q)
                or q == a or len(a) > 16 and a.count(a[:12]) >= 3):
            return
        task = belle.classify(q, a)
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
