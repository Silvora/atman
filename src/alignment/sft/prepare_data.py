"""清理专项 SFT 与通用 SFT 的重复，并合并 M 的公开后训练样本。"""

from collections import Counter
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq

from ...pretraining.data import sha256_file
from ..data import ROOT, _conversation, _examples, dialogue_digest, dialogue_identity, is_validation, load_sft_tokenizer
from .multitask import CJK, excluded_prompts, normalized, user_keys
from .comparison import GENERAL, OUTPUT as COMPARISON, TOKENIZER
from ..sources.math import NUMBER, equation_value


RAW = ROOT / "data/raw"
OUTPUT = COMPARISON.with_name("sft_specialty")
BASE_SPECIALTY = RAW / "sft_multitask_full_zh.parquet"
MAX_SEQ_LEN = 512
FILTER_VERSION = 4
ARITHMETIC = re.compile(r"[0-9(][0-9.+*/() \-]*[0-9)]")
POEM = re.compile(r"^(.+《[^》]+》)里，「([\u3400-\u9fff]{5}|[\u3400-\u9fff]{7})」的下一句是什么？只写下一句。$")
BROKEN_PASSAGE = re.compile(r"<[^>]+>|https?://|\ufffd|学名[：:][，。,]|[◆■□]{2,}")
SOURCES = ("minimind_agent_rl_math.jsonl", "tinybrain_rl_small.parquet")
EVAL_SUITES = (*sorted((ROOT / "data/eval").glob("*.jsonl")), GENERAL.with_name("heldout.jsonl"))


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def parquet_rows(path, columns=None):
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=2048, columns=columns):
            yield from batch.to_pylist()


def messages(*turns):
    return [{"role": role, "content": text} for role, text in turns]


def math_candidate(row):
    """复核上游算术答案。运算符和操作数一项不改。"""
    conversation = row["conversations"]
    if [message["role"] for message in conversation] != ["system", "user", "assistant"]:
        return None
    question = conversation[1]["content"]
    answers = row["gt"]
    expressions = ARITHMETIC.findall(question)
    if (not CJK.search(question) or not answers or len(expressions) != len(answers)
            or not all(isinstance(answer, str) and NUMBER.fullmatch(answer) for answer in answers)):
        return None
    try:
        results = [equation_value("x=" + expr, allow_powers=True) for expr in expressions]
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None
    if results != [Fraction(answer) for answer in answers]:
        return None
    return "基础算术", messages(("user", question), ("assistant", "，".join(answers)))


def reading_parts(prompt):
    header, separator, question = prompt.rpartition("\n问题：")
    _, label, passage = header.partition("\n\n材料：")
    return (passage.strip(), question.strip()) if separator and label else ("", "")


def cmrc_training_answers():
    """使用本地 CMRC2018 训练分区复核上游阅读题的题面和答案。"""
    data = json.loads((RAW / "cmrc2018_train.json").read_bytes())
    answers = {}
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            passage = normalized(paragraph["context"])
            for row in paragraph["qas"]:
                key = (passage, normalized(row["question"]))
                answers.setdefault(key, set()).update(a["text"] for a in row["answers"])
    return answers


def rl_candidate(row, cmrc_answers, heldout_passages, heldout_poems):
    """收录短摘录与格式一致的诗句，并按文章和作品检查上游评测重叠。"""
    original = row["messages"]
    if len(original) != 1 or original[0]["role"] != "user" or not row["answer"]:
        return None
    question = original[0]["content"]
    if row["reward"] == "reading":
        material, query = reading_parts(question)
        key = (normalized(material), normalized(query))
        if not material or not query or BROKEN_PASSAGE.search(material) or key[0] in heldout_passages:
            return None
        gold = cmrc_answers.get(key, set())
        alternatives = json.loads(row["answer"])
        if not gold or not isinstance(alternatives, list) or "答案：…" not in question:
            return None
        answer = next((text for text in alternatives if isinstance(text, str) and text in gold
                       and 0 < len(text) <= 32 and text in material
                       and not re.search(r"[\n<>]|[。！？].+", text)), None)
        if answer:
            return "阅读理解", messages(("user", question), ("assistant", f"答案：{answer}"))
    if row["reward"] == "cloze":
        poem = POEM.fullmatch(question)
        answer = row["answer"]
        if (poem and normalized(poem[1]) not in heldout_poems and poem[2] != answer
                and len(poem[2]) == len(answer) and all(CJK.fullmatch(char) for char in answer)):
            return "诗词填空", messages(("user", question), ("assistant", answer))
    return None


def heldout_groups():
    passages, poems = set(), set()
    for row in parquet_rows(RAW / "eval_tasks.parquet", ["messages", "reward"]):
        for turn in row["messages"]:
            if turn["role"] != "user":
                continue
            if row["reward"] == "reading":
                passages.add(normalized(reading_parts(turn["content"])[0]))
            if row["reward"] == "cloze" and (poem := POEM.fullmatch(turn["content"])):
                poems.add(normalized(poem[1]))
    return passages, poems


def heldout_prompts(comparison_evaluation):
    blocked = excluded_prompts(ROOT)
    for path in EVAL_SUITES:
        for row in json_rows(path):
            blocked.update(user_keys(row["messages"]))
    for case in json_rows(comparison_evaluation):
        blocked.update(normalized(turn["user"]) for turn in case["turns"])
    return blocked


def collect(blocked, tokenizer, ids):
    candidates = {}
    counts = {name: Counter() for name in SOURCES}
    cmrc_answers = cmrc_training_answers()
    heldout_passages, heldout_poems = heldout_groups()
    inputs = (
        (SOURCES[0], json_rows(RAW / SOURCES[0]), math_candidate),
        (SOURCES[1], parquet_rows(RAW / SOURCES[1], ["messages", "reward", "answer"]),
         lambda row: rl_candidate(row, cmrc_answers, heldout_passages, heldout_poems)),
    )
    for name, rows, select in inputs:
        stats = counts[name]
        for index, row in enumerate(rows, 1):
            stats["read"] += 1
            candidate = select(row)
            if candidate is None:
                stats["outside_selected_tasks_or_unverified"] += 1
                continue
            task, dialogue = candidate
            keys = tuple(user_keys(dialogue))
            if not all(keys) or blocked.intersection(keys):
                stats["heldout_or_empty_prompt"] += 1
                continue
            if keys in candidates:
                stats["duplicate_new_prompt"] += 1
                continue
            encodings = tokenizer.encode_batch([turn["content"] for turn in dialogue], add_special_tokens=False)
            width = 1 + 2 * len(dialogue) + sum(len(seq.ids) for seq in encodings)
            if width > MAX_SEQ_LEN:
                stats["over_context"] += 1
                continue
            turns = [(turn["role"], turn["content"]) for turn in dialogue]
            # 检查专项训练实际编码是否保留整段历史并产生单个监督窗口。
            windows = list(_examples(turns, iter(encodings), ids, MAX_SEQ_LEN, final_only=True))
            if len(windows) != 1 or len(windows[0][0]) != width:
                raise ValueError(f"{name} 第 {index} 行的完整上下文编码不一致")
            candidates[keys] = dict(messages=dialogue, task=task, source=name, source_ref=str(index))
        print(f"{name} 已检查 {stats['read']:,} 条，累计候选 {len(candidates):,} 条", flush=True)
    return candidates, counts


def remove_existing(candidates, counts, paths):
    """排除已用的用户历史，并识别换了问题模板的同一道 CMRC 阅读题。"""
    cmrc_questions = {
        key: normalized(reading_parts(row["messages"][0]["content"])[1])
        for key, row in candidates.items() if row["task"] == "阅读理解"
    }
    used_questions = set()
    for path in paths:
        for row in parquet_rows(path, ["messages", "source"]):
            history = tuple(user_keys(row["messages"]))
            for end in range(1, len(history) + 1):
                duplicate = candidates.pop(history[:end], None)
                if duplicate is not None:
                    counts[duplicate["source"]]["duplicate_existing_prompt"] += 1
            if row["source"] == "cmrc2018":
                prompt = row["messages"][0]["content"]
                used_questions.add(normalized(prompt.rpartition("\n问题：")[2].split("\n", 1)[0]))
    for key, question in cmrc_questions.items():
        if question in used_questions and (duplicate := candidates.pop(key, None)) is not None:
            counts[duplicate["source"]]["duplicate_existing_cmrc_question"] += 1


def general_replies(path):
    """通用训练监督每一轮助手回复，专项训练只监督最后一轮。"""
    replies = {}
    seen = set()
    for row in parquet_rows(path, ["messages"]):
        turns, error = _conversation(row["messages"])
        if error:
            continue
        conversation = dialogue_identity(turns)
        if conversation in seen:
            continue
        seen.add(conversation)
        validation = is_validation(dialogue_digest(turns))
        for end, (role, _) in enumerate(turns, 1):
            if role == "assistant":
                key = conversation if end == len(turns) else dialogue_identity(turns[:end])
                replies[key] = validation or replies.get(key, False)
    return replies


def write_specialty(destination, base, general, supplements):
    replies = general_replies(general)
    removed = Counter(train=0, validation=0, specialty=0)
    seen = set()
    with ExitStack() as stack:
        original, previous = (stack.enter_context(pq.ParquetFile(path)) for path in (base, BASE_SPECIALTY))
        base_rows = original.metadata.num_rows + previous.metadata.num_rows
        schema = original.schema_arrow
        writer = stack.enter_context(pq.ParquetWriter(destination, schema, compression="zstd"))
        supplemental = pa.Table.from_pylist(list(supplements), schema=schema).to_batches(max_chunksize=4096)
        added_from_previous = 0
        for label, batches in (("primary", original.iter_batches(batch_size=4096)),
                               ("previous", previous.iter_batches(batch_size=4096)),
                               ("supplemental", supplemental)):
            for batch in batches:
                keep = []
                for index, messages in enumerate(batch.column("messages").to_pylist()):
                    turns, error = _conversation(messages)
                    if error:
                        raise ValueError(f"专项语料含无效对话：{error}")
                    key = dialogue_identity(turns)
                    if key in seen:
                        removed["specialty"] += 1
                        continue
                    seen.add(key)
                    if key in replies:
                        removed["validation" if replies[key] else "train"] += 1
                        continue
                    keep.append(index)
                if keep:
                    # 来源列与训练文本保留原样，统一底表的列顺序与类型。
                    selected = batch.select(schema.names).take(pa.array(keep, type=pa.int32()))
                    writer.write_table(pa.Table.from_batches([selected]).cast(schema))
                if label == "previous":
                    added_from_previous += len(keep)
    return base_rows, added_from_previous, dict(removed)


def prepare(staged, base, comparison_evaluation):
    blocked = heldout_prompts(comparison_evaluation)
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    supplements, stats = collect(blocked, tokenizer, ids)
    remove_existing(supplements, stats, (base, BASE_SPECIALTY, GENERAL))
    if not supplements:
        raise ValueError("公开后训练来源没有可新增的专项样本")
    base_rows, recovered, removed = write_specialty(staged / "train.parquet", base, GENERAL, supplements.values())
    by_task = Counter()
    for row in supplements.values():
        by_task[row["task"]] += 1
        stats[row["source"]]["accepted"] += 1
    return dict(input_base_rows=base_rows, recovered_from_previous=recovered,
                added_rows=len(supplements), removed_duplicates=removed,
                train_rows=base_rows + len(supplements) - sum(removed.values()),
                added_by_task=dict(by_task), by_source={name: dict(counter) for name, counter in stats.items()},
                max_seq_len=MAX_SEQ_LEN, train_sha256=sha256_file(staged / "train.parquet"),
                filter_version=FILTER_VERSION)


def main():
    base = COMPARISON / "train.parquet"
    comparison_evaluation = COMPARISON / "evaluation.jsonl"
    output = OUTPUT
    raw_inputs = (*SOURCES, "sft_small.parquet", "sft_heldout.parquet", "eval_tasks.parquet", "cmrc2018_train.json")
    paths = (base, BASE_SPECIALTY, comparison_evaluation, GENERAL, TOKENIZER, *EVAL_SUITES,
             *(RAW / name for name in raw_inputs))
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"):
        inputs = {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}
        manifest_path = output / "manifest.json"
        previous = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
        if previous.get("filter_version") != FILTER_VERSION or previous.get("input_sha256") != inputs:
            with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
                staged = Path(temporary) / "data"
                staged.mkdir()
                manifest = prepare(staged, base, comparison_evaluation)
                manifest["input_sha256"] = inputs
                (staged / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                output.mkdir(exist_ok=True)
                (staged / "train.parquet").replace(output / "train.parquet")
                (staged / "manifest.json").replace(manifest_path)
        manifest = json.loads(manifest_path.read_bytes())
        if manifest["input_sha256"] != inputs or sha256_file(output / "train.parquet") != manifest["train_sha256"]:
            raise ValueError(f"专项语料与已保存指纹不符：{output}")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
