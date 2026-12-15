"""按上游偏好标注和可复核记录分别筛选，生成 S、M 共用的 DPO 数据。"""

from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import re
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from ...pretraining.data import sha256_file
from ..data import ROOT, load_sft_tokenizer, preference_identity
from ..sft.multitask import excluded_prompts, natural_candidate, normalized, user_keys
from ..sources.structured import pick
from .pairs import (FCGEC, RISAWOZ, TABLEQA, edit_pairs, revision_candidates, state_pairs,
                    table_candidates, table_pairs as annotated_table_pairs)
from ..prepare import OUTPUT as ALIGNMENT, RAW, json_rows, record_pairs, table_pairs
from .data import INTEGER_EQUATION, OPERATIONS, SPLITS, normal, prompt_hash, unpack


OUTPUT = ALIGNMENT.with_name("dpo_shared")
SOURCES = (ALIGNMENT, ALIGNMENT.with_name("dpo_expanded"))
RECORD_FILES = (TABLEQA, RISAWOZ, FCGEC, "public_notice_records.jsonl", "cn_rail_lines.json")
FORMAT_VERSION = 5
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
PUBLIC = {"coig_p", "minimind"}
IDENTIFIERS = {"wrong_identifier", "previous_identifier"}
SPECIAL = re.compile(r"<\||</?(?:think|tool_call|tool_response)>|\ufffd")
REPEATED = re.compile(r"(.{3,30})\1{2,}|(.)\2{6,}")
INCOMPLETE = re.compile(
    r"请提供|无法回答|不知道|不能回答|没有足够的信息|不太清楚|不太确定|作为AI|"
    r"我(?:在.{0,15}的位置|住在|附近|所在的|的家乡|是.{0,18}(?:店|公司|系统|模型))|"
    r"^我(?:可以|很乐意|会尽力).{0,15}(?:回答|提供帮助|帮助你)[。！]$"
)


def record_key(row, source):
    return (source, row["source_ref"], row["task"], row["negative_type"],
            tuple((m["role"], m["content"]) for m in row["messages"]), row["chosen"], row["rejected"])


def verified_record_keys():
    """从原表、公告、铁路记录和对话槽位标注重算偏好对。"""
    keys = {record_key(row, row["source"]) for batch in (table_pairs(), record_pairs()) for row in batch}
    keys.update(record_key(row, f"annotated_{row['source']}")
                for batch in (annotated_table_pairs(RAW), state_pairs(RAW), edit_pairs(RAW)) for row in batch)
    return keys


def verified_error_keys():
    # 只使用能够从原始标注重建正确答案、且有来源记录的历史真实错答。
    answers = set()
    for batch in (table_candidates(RAW, 2500, both_directions=True), revision_candidates(RAW, 2500)):
        for case in batch:
            expected = case["expected"]
            if isinstance(expected, dict):
                expected = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
            answers.add((case["source_ref"], case["group"], prompt_hash(case["messages"]), expected))
    keys = set()
    for name in ("dpo_m_verified_errors.jsonl", "dpo_m_multiturn_errors.jsonl"):
        path = RAW / name
        if not path.exists():
            continue
        for row in json_rows(path):
            ref = (row["source_ref"], row["group"], prompt_hash(row["messages"]), row["chosen"])
            if ref in answers and row["stop_reason"] in ("<|end|>", "<|eos|>"):
                keys.add((*ref, row["rejected"], row["checkpoint_sha256"]))
    return keys


def topic_overlap(history, answer):
    # 检查答复是否复用了上文中的中文词组。
    words = set(re.findall(r"(?=([一-鿿]{2}))", answer))
    words.difference_update({"可以", "这个", "一个", "什么", "怎么", "如何", "我的", "你的", "一些",
                             "这些", "我们", "好的", "这是", "问题", "他们", "需要", "应该"})
    return any(word in msg["content"] for msg in history for word in words)


def public_task(row):
    """开放问答保留原始排序，复用 SFT 的完整对话与优选回复质量检查。"""
    a, b = row["chosen"].strip(), row["rejected"].strip()
    if row["source"] not in PUBLIC or not row.get("source_ref") or len(a) > 320:
        return None
    domain = row["source_ref"].rsplit(":", 1)[-1] if row["source"] == "coig_p" else None
    if domain in {"math", "code", "role"}:
        return None
    if INCOMPLETE.search(a) or re.search(r"多项式|概率密度|自指命题|猜想|定理|悖论|微积分|代数式|全球排名",
                                         row["messages"][-1]["content"]):
        return None
    if normalized(a) == normalized(b) or not normalized(b):
        return None
    # 过滤明显的套话、残缺列表和可直接证伪的算式。
    if re.search(r"^(?:[A-E][.、:：]|选项[一二三四A-E])", a, re.M):
        return None
    for expression in re.split(r"[，,。；;\n]", normal(a).replace("−", "-")):
        expression = re.sub(r"^(?:计算)?结果(?:为|是|:)\s*", "", expression.strip())
        match = INTEGER_EQUATION.fullmatch(expression)
        if not match:
            continue
        left, op, right, value = match.groups()
        if OPERATIONS[op](int(left), int(right)) != int(value):
            return None
    history = row["messages"]
    candidate = natural_candidate([*history, {"role": "assistant", "content": a}],
                                  full_history=True, restrict_advice_topics=False)
    if not candidate or REPEATED.search(a):
        return None
    task = candidate[0]
    if task == "翻译":
        # 译本有时把目标语言的答案也翻成中文。只收能检查输出语言的中英互译。
        question = history[-1]["content"]
        if re.search(r"(?:成|为|用|到)英(?:文|语)", question):
            if len(re.findall(r"[a-zA-Z]", a)) < len(a) * 0.55:
                return None
        elif not (re.search(r"(?:成|为|用|到)(?:中文|汉语)", question) and
                  re.search("[a-zA-Z]{3}", question) and re.search("[一-鿿]{2}", a)):
            return None
    if task not in {"翻译", "改写润色", "写作与表达"} and not topic_overlap(history, a):
        return None
    if domain == "logic":
        # 避免把冷门人名、日期的无依据猜测排在澄清请求之前。
        if INCOMPLETE.search(b) or re.search(r"不确定|不了解|没有找到|无法确认|抱歉", b):
            return None
        return "知识问答与推理"
    return task


def explicit_replacement(row):
    """复核原句中只有一处指定替换，剔除单纯删除或插入造成的长度偏好。"""
    edit = re.fullmatch(r"把“(.+?)”改成“(.+?)”。其余内容保留，给我改完的整句。", row["messages"][-1]["content"])
    if not edit:
        return False
    old, new = edit.groups()
    draft = row["rejected"]
    if draft.count(old) != 1 or draft.replace(old, new) != row["chosen"]:
        return False
    while old and new and old[0] == new[0]:
        old, new = old[1:], new[1:]
    while old and new and old[-1] == new[-1]:
        old, new = old[:-1], new[:-1]
    return bool(old and new)


def evaluation_keys(paths):
    blocked = excluded_prompts(ROOT)
    groups = set()
    for path in paths:
        for row in json_rows(path):
            blocked.update(user_keys(row.get("messages", [])))
            blocked.update(normalized(turn["user"]) for turn in row.get("turns", []))
            if row.get("group"):
                groups.add(row["group"])
    return blocked, groups


def rows(sources):
    for split in ("validation", "train"):
        for source in sources:
            for row in json_rows(source / f"{split}.jsonl"):
                yield split, row


def validation_histories(candidates):
    """原验证数据优先，同一历史和同一来源组的样本一并划入验证。"""
    heldout = set()
    groups_by_prompt, prompts_by_group = defaultdict(set), defaultdict(set)
    for split, row in candidates:
        group = row.get("group")
        if split != "validation" and not group:
            continue
        prompt = prompt_hash(row["messages"])
        if split == "validation":
            heldout.add(prompt)
        if group:
            # 两个表格构建器可能引用同一张原表，合并后仍按原数据集划分。
            groups_by_prompt[prompt].add(group)
            prompts_by_group[group].add(prompt)

    pending = list(heldout)
    visited = set()
    while pending:
        for group in groups_by_prompt.get(pending.pop(), ()):
            if group not in visited:
                visited.add(group)
                linked = prompts_by_group[group] - heldout
                heldout.update(linked)
                pending.extend(linked)
    return heldout


def screened_rows(sources, blocked, groups, discarded):
    verified = verified_record_keys()
    errors = verified_error_keys()
    for split, row in rows(sources):
        source = row["source"]
        reasons = discarded[source]
        # 人工抽查发现此译本频繁出现语义错位，无法从译文可靠恢复原始偏好。
        if source == "hh_rlhf_cn_helpful":
            reasons["unreliable_translation"] += 1
            continue
        try:
            row.update(unpack(row))
        except ValueError as error:
            reasons[str(error)] += 1
            continue
        if row.get("group") in groups or blocked.intersection(user_keys(row["messages"])):
            reasons["heldout"] += 1
            continue
        if any(SPECIAL.search(text) for text in [row["chosen"], row["rejected"],
                                                 *(m["content"] for m in row["messages"])]):
            reasons["control_token"] += 1
            continue
        if source in PUBLIC:
            task = public_task(row)
            if not task:
                reasons["public_quality"] += 1
                continue
            row.update(task=task, negative_type="upstream_preference")
        elif source == "m_verified_errors":
            key = (row["source_ref"], row.get("group"), prompt_hash(row["messages"]),
                   row["chosen"], row["rejected"], row.get("checkpoint_sha256"))
            if key not in errors:
                reasons["unverified_error"] += 1
                continue
            row["negative_type"] = "recorded_error"
        elif not row.get("negative_type") or not row.get("task") or record_key(row, source) not in verified:
            reasons["unverified_record"] += 1
            continue
        if source == f"annotated_{FCGEC}":
            # 只使用用户明确指定修改内容的样本，避免大量相同的泛化追问。
            if not explicit_replacement(row):
                reasons["not_explicit_replacement"] += 1
                continue
            row["task"] = "多轮改稿"
        yield split, row


def encoded_candidates(records, tokenizer, discarded):
    # 共同前缀、两条回答都须完整，开放题还要避免仅凭回答长度区分偏好。
    while batch := list(islice(records, 512)):
        texts = dict.fromkeys(text for _, row in batch for text in (
            *(m["content"] for m in row["messages"]), row["chosen"], row["rejected"]))
        encoded = tokenizer.encode_batch_fast(list(texts), add_special_tokens=False)
        tokens = {text: item.ids for text, item in zip(texts, encoded, strict=True)}
        for split, row in batch:
            reasons = discarded[row["source"]]
            history = row["messages"]
            prefix = 2 + sum(2 + len(tokens[m["content"]]) for m in history)
            a, b = tokens[row["chosen"]], tokens[row["rejected"]]
            if not a or not b or a == b:
                reasons["identical_or_empty"] += 1
            elif prefix + max(len(a), len(b)) > 512:
                reasons["over_context"] += 1
            elif row["source"] in PUBLIC and (len(a) > 128 or abs(len(a) - len(b)) > 48):
                reasons["answer_length"] += 1
            else:
                yield split, row


def select_pairs(candidates, discarded):
    """每个提示选一对。优先选方向一致、且多次获选的答案，保留相应原始负例。"""
    by_prompt = defaultdict(list)
    seen = set()
    for split, row in candidates:
        _, a, b = preference_identity(row["messages"], row["chosen"], row["rejected"])
        prompt = prompt_hash(row["messages"])
        key = (prompt, a, b)
        if a == b or key in seen:
            discarded[row["source"]]["duplicate_or_identical"] += 1
            continue
        seen.add(key)
        by_prompt[prompt].append((a, b, row))

    representatives = {}
    for prompt, pairs in by_prompt.items():
        wins = Counter(a for a, _, _ in pairs)
        losses = Counter(b for _, b, _ in pairs)
        for a, b, row in pairs:
            if losses[a] or wins[b]:
                discarded[row["source"]]["ambiguous_direction"] += 1
                continue
            # 一条编号原记录可能产生六个模板变体，固定散列打散字段位置。
            key = prompt
            if row.get("negative_type") in IDENTIFIERS:
                key = (row["source"], row["source_ref"])
            rank = (wins[a], losses[b], pick(prompt + row["chosen"] + row["rejected"]))
            old = representatives.get(key)
            if old and old[0] >= rank:
                discarded[row["source"]]["alternative"] += 1
                continue
            if old:
                discarded[old[1]["source"]]["alternative"] += 1
            representatives[key] = (rank, row)
    return [row for _, row in representatives.values()]


def publish(sources, staged, evaluation):
    blocked, groups = evaluation_keys(evaluation)
    tokenizer, _ = load_sft_tokenizer(TOKENIZER)
    discarded = defaultdict(Counter)
    records = screened_rows(sources, blocked, groups, discarded)
    candidates = list(encoded_candidates(records, tokenizer, discarded))
    heldout = validation_histories(candidates)
    selected = select_pairs(candidates, discarded)
    counts = Counter()
    by_source = defaultdict(Counter)
    by_task = defaultdict(Counter)
    with ExitStack() as stack:
        writers = {split: stack.enter_context((staged / f"{split}.jsonl").open("w", encoding="utf-8"))
                   for split in SPLITS}
        for row in selected:
            split = "validation" if prompt_hash(row["messages"]) in heldout else "train"
            writers[split].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[split] += 1
            by_source[row["source"]][split] += 1
            by_task[row["task"]][split] += 1
    for split in SPLITS:
        if not counts[split] or not any(by_source[name][split] for name in PUBLIC):
            raise ValueError(f"共享 DPO {split} 缺少通用偏好对")
    return {"counts": counts, "source_counts": by_source, "task_counts": by_task,
            "excluded_by_reason": discarded,
            "files_sha256": {split: sha256_file(staged / f"{split}.jsonl") for split in SPLITS}}


def main():
    if not ALIGNMENT.is_dir():
        from ..prepare import main as prepare_alignment
        prepare_alignment()
    if not SOURCES[1].is_dir():
        from .expanded import main as prepare_expanded
        prepare_expanded()
    files = [source / f"{split}.jsonl" for source in SOURCES for split in SPLITS]
    evaluation = sorted((ROOT / "data/eval").glob("*.jsonl"))
    for path in (ALIGNMENT / "heldout.jsonl", ALIGNMENT.parent / "specialty_m_comparison/evaluation.jsonl"):
        if path.is_file():
            evaluation.append(path)
    files.extend([*evaluation, TOKENIZER, RAW / "sft_heldout.parquet", RAW / "eval_tasks.parquet",
                  RAW / "sft_small.parquet"])
    files.extend(path for path in (RAW / "dpo_m_verified_errors.jsonl", RAW / "dpo_m_multiturn_errors.jsonl")
                 if path.is_file())
    with FileLock(str(OUTPUT) + ".lock"):
        settings = {"format_version": FORMAT_VERSION,
                    "inputs_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in files},
                    "record_files_sha256": {name: sha256_file(RAW / name) for name in RECORD_FILES}}
        manifest_path = OUTPUT / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
        if any(manifest.get(key) != value for key, value in settings.items()):
            with TemporaryDirectory(prefix=".dpo-shared-", dir=OUTPUT.parent) as temporary:
                staged = Path(temporary)
                manifest = {**settings, **publish(SOURCES, staged, evaluation)}
                (staged / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                OUTPUT.mkdir(exist_ok=True)
                for name in ("train.jsonl", "validation.jsonl", "manifest.json"):
                    (staged / name).replace(OUTPUT / name)
        for split, digest in manifest["files_sha256"].items():
            if sha256_file(OUTPUT / f"{split}.jsonl") != digest:
                raise ValueError(f"共享 DPO 数据校验失败：{split}")
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
