"""在共享专项语料中加入来源可回查的公开训练集。"""

from collections import Counter, defaultdict
import hashlib
import json
import re
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq

from ..data import ROOT, load_sft_tokenizer
from .multitask import CJK, excluded_prompts, natural_candidate, normalized, user_keys
from ..prepare import OUTPUT as ALIGNMENT
from ..sources.structured import PHONE, text as detokenize
from ...pretraining.data import sha256_file

RAW = ROOT / "data/raw"
BASE = ALIGNMENT / "specialty.parquet"
OUTPUT = ALIGNMENT / "specialty_public.parquet"
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
METADATA = b"specialty_public_manifest"
# 按通用 SFT 已有词表和训练窗口过滤完整对话，保留最后一句和结束标记。
WIDTH = 512
FIELD = re.compile(r"地址|位置|电话|联系方式|开放时间|营业时间|几点|门票|价格|多少钱|评分|编号|代码")
FILTER = re.compile(r"<\||</?(?:think|tool)|�")
DUREADER = RAW / "dureader_robust-data.tar.gz"
DUEE = RAW / "duee_1_0.zip"
RISA = RAW / "risawoz_rewrite.zip"
REWRITE = RAW / "dialogue_rewrite_train.txt"
CQIA = {
    "cqia_10why.jsonl": "知识解释",
    "cqia_wikihow.jsonl": "实用建议",
    "cqia_zhihu.jsonl": None,
    "cqia_classical_translation.jsonl": "翻译",
}


def pair(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def row(task, path, ref, messages):
    return {"task": task, "source": path.name, "source_ref": str(ref), "messages": messages}


def dureader_rows():
    with open_tar(DUREADER, "r:gz") as archive:
        articles = json.load(archive.extractfile("dureader_robust-data/train.json"))["data"]
    for article in articles:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                question = qa["question"].strip()
                answers = {a["text"] for a in qa["answers"] if a["text"]
                           and 0 <= a["answer_start"]
                           and context[a["answer_start"]:a["answer_start"] + len(a["text"])] == a["text"]}
                if not question or len(answers) != 1:
                    continue
                answer = next(iter(answers))
                if re.fullmatch(r"[0-9A-Z-]+", answer) and re.search(r"编号|代码|编码", question):
                    task = "号码提取"
                else:
                    task = "字段提取" if FIELD.search(question) else "阅读理解"
                prompt = f"阅读材料，摘录原文中的答案。\n材料：{context}\n问题：{question}"
                yield row(task, DUREADER, qa["id"], pair(prompt, answer)), question


def duee_rows():
    with ZipFile(DUEE) as archive, archive.open("DuEE_1_0/train.json") as lines:
        for line in lines:
            record = json.loads(line)
            material = record["text"]
            events = []
            for event in record["event_list"]:
                fields = defaultdict(list)
                for arg in event["arguments"]:
                    value = arg["argument"]
                    start = arg["argument_start_index"]
                    if value and start >= 0 and material[start:start + len(value)] == value:
                        values = fields[arg["role"]]
                        if value not in values:
                            values.append(value)
                if fields:
                    events.append({"事件类型": event["event_type"], "字段": dict(fields)})
            if not events:
                continue
            prompt = ("根据材料提取有明确文字依据的事件信息。只输出 JSON 数组。"
                      "每项使用「事件类型」和「字段」，字段值用字符串数组。\n材料：" + material)
            answer = json.dumps(events, ensure_ascii=False, separators=(",", ":"))
            yield row("JSON结构化", DUEE, record["id"], pair(prompt, answer)), material


def risawoz_rows():
    member = ("task5-data-Unified-generative-ellipsis-and-coreference-resolution/"
              "all_train10000.json")
    with ZipFile(RISA) as archive, archive.open(member) as stream:
        dialogs = json.load(stream)
    for dialog in dialogs:
        history = []
        for index, turn in enumerate(dialog["dial"]):
            user = turn["usr"]
            question = detokenize(user["transcript"])
            complete = detokenize(user["transcript_complete"])
            reply = detokenize(turn["sys"]["sent"])
            if not question or not reply:
                break
            if history and user["phenomena"] != "无" and normalized(question) != normalized(complete):
                ref = f"dialogue:{dialog['dialogue_id']}:turn:{index}"
                context = history[-6:]
                if FIELD.search(question):
                    # 使用原来客服角色的回复。只纳入明确回答字段的轮次。
                    if re.search(r"(?:不知道|没查到|没有查到|请问您|暂未|稍等)", reply) is None:
                        yield row("多轮字段追问", RISA, ref, context + pair(question, reply)), complete
                elif CJK.search(complete):
                    prompt = f"根据前文把这句补充成独立的一句话，保留原意：{question}"
                    yield row("多轮记忆", RISA, ref, context + pair(prompt, complete)), question
            history.extend(pair(question, reply))


def rewrite_rows():
    with REWRITE.open(encoding="utf-8") as lines:
        for line_number, line in enumerate(lines, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 4:
                continue
            first_question, first_reply, question, rewritten = map(str.strip, fields)
            if not all(fields) or normalized(question) == normalized(rewritten):
                continue
            prompt = f"根据上文把这句改写成一句独立的话，只输出改写后的句子：{question}"
            messages = pair(first_question, first_reply) + pair(prompt, rewritten)
            yield row("多轮记忆", REWRITE, line_number, messages), question


def cqia_rows():
    for filename, task in CQIA.items():
        path = RAW / filename
        with path.open(encoding="utf-8") as lines:
            for line_number, line in enumerate(lines, 1):
                record = json.loads(line)
                if record["human_verified"] is not True or record["answer_from"] != "human":
                    continue
                question = "\n".join(x.strip() for x in (record["instruction"], record["input"]) if x)
                candidate = natural_candidate(pair(question, record["output"]), full_history=True)
                if candidate is not None:
                    inferred, messages = candidate
                    yield row(task or inferred, path, line_number, messages), record["instruction"]


def history_key(messages):
    return hashlib.sha256("\0".join(user_keys(messages)).encode()).digest()


def evaluation_prompts():
    blocked = excluded_prompts(ROOT)
    for path in [*sorted((ROOT / "data/eval").glob("*.jsonl")), ALIGNMENT / "heldout.jsonl"]:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                blocked.update(user_keys(json.loads(line)["messages"]))
    blocked.discard("")
    return blocked


def prepare(staged):
    tokenizer, _ = load_sft_tokenizer(TOKENIZER)
    excluded = evaluation_prompts()
    sources = defaultdict(Counter)
    rejected = Counter()
    previous = Counter()
    added = Counter()
    seen = set()

    with pq.ParquetFile(BASE) as base:
        schema = base.schema_arrow.remove_metadata()
        with pq.ParquetWriter(staged, schema, compression="zstd") as writer:
            for batch in base.iter_batches(batch_size=4096):
                for record in batch.to_pylist():
                    task = record["task"]
                    previous[task] += 1
                    sources[task][record["source"]] += 1
                    seen.add(history_key(record["messages"]))
                writer.write_batch(batch.replace_schema_metadata(None))

            for reader in (dureader_rows, duee_rows, risawoz_rows, rewrite_rows, cqia_rows):
                pending = []
                for record, original in reader():
                    messages = record["messages"]
                    source = record["source"]
                    keys = user_keys(messages)
                    key = history_key(messages)
                    texts = [message["content"] for message in messages]
                    if excluded.intersection((*keys, normalized(original))):
                        rejected[(source, "与评测重叠")] += 1
                    elif key in seen:
                        rejected[(source, "提示重复")] += 1
                    elif not all(text.strip() for text in texts) or any(FILTER.search(text) for text in texts):
                        rejected[(source, "无效文本")] += 1
                    elif any(PHONE.search(text) for text in texts) and source in {RISA.name, REWRITE.name}:
                        rejected[(source, "对话含电话号码")] += 1
                    elif sum(len(enc.ids) + 2 for enc in tokenizer.encode_batch(texts, add_special_tokens=False)) + 1 > WIDTH:
                        rejected[(source, "超过 512 token")] += 1
                    else:
                        seen.add(key)
                        added[record["task"]] += 1
                        sources[record["task"]][source] += 1
                        pending.append(record)
                    if len(pending) == 4096:
                        writer.write_table(pa.Table.from_pylist(pending, schema=schema))
                        pending.clear()
                if pending:
                    writer.write_table(pa.Table.from_pylist(pending, schema=schema))

            if not added:
                raise ValueError("公开来源没有可用的新增专项样本")
            totals = previous + added
            manifest = {
                "base_sha256": sha256_file(BASE),
                "tokenizer_sha256": sha256_file(TOKENIZER),
                "max_tokens": WIDTH,
                "rows": totals.total(),
                "added_rows": added.total(),
                "tasks": {task: {"previous": previous[task], "added": added[task],
                                 "total": totals[task], "sources": dict(sources[task].most_common())}
                          for task in sorted(totals)},
                "rejected_candidates": {f"{source}/{reason}": n for (source, reason), n in rejected.items()},
                "download_sha256": {path.name: sha256_file(path)
                                    for path in (DUREADER, DUEE, RISA, REWRITE, *(RAW / name for name in CQIA))},
            }
            writer.add_key_value_metadata({METADATA: json.dumps(manifest, ensure_ascii=False)})
    return manifest


def main():
    if not BASE.is_file():
        raise FileNotFoundError(f"{BASE} 缺失，请先准备共享对齐数据。")
    with FileLock(str(OUTPUT) + ".lock"):
        if OUTPUT.exists():
            metadata = pq.read_metadata(OUTPUT).metadata or {}
            old = json.loads(metadata.get(METADATA, b"{}"))
            if (old.get("base_sha256") == sha256_file(BASE)
                    and old.get("tokenizer_sha256") == sha256_file(TOKENIZER)
                    and old.get("download_sha256") == {p.name: sha256_file(p) for p in
                        (DUREADER, DUEE, RISA, REWRITE, *(RAW / n for n in CQIA))}):
                return
        with TemporaryDirectory(prefix=".specialty-public-", dir=OUTPUT.parent) as directory:
            staged = Path(directory) / OUTPUT.name
            manifest = prepare(staged)
            staged.replace(OUTPUT)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
