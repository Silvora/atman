"""按上游偏好标注和可复核记录分别筛选，生成 S、M 共用的 DPO 数据。"""

from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import re
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from ...pretraining.data import sha256_file
from ..data import ROOT, _conversation, dialogue_digest, is_validation, load_sft_tokenizer, preference_identity
from ..sft.multitask import excluded_prompts, natural_candidate, normalized, user_keys
from ..sources.structured import pick, record_bucket
from .pairs import (FCGEC, RISAWOZ, TABLEQA, SOURCES, edit_pairs, revision_candidates, state_pairs,
                    table_candidates, table_pairs as annotated_table_pairs)
from ..prepare import OUTPUT as ALIGNMENT, RAW, general_rows, json_rows, record_pairs, table_pairs
from ...utils.training_config import DPO_CONFIG, load_config
from ...pretraining.supplement import canonical, DIGITS
from ..sources.math import protected_questions
from .data import public_pairs, minimind_source, download_public
from .verified import TARGETS, category, numeric_preference, split_for, verified_rows
from .data import INTEGER_EQUATION, OPERATIONS, SPLITS, normal, prompt_hash, unpack


OUTPUT = ALIGNMENT.with_name("dpo_shared")
RECORD_FILES = (TABLEQA, RISAWOZ, FCGEC, "cn_rail_lines.json", "math23k_train.json", "bq_corpus.zip",
                "cmrc2018_train.json", "drcd_train.json", "minimind_agent_rl_math.jsonl", "nlpcc_kbqa.train", "ape210k_valid.jsonl",
                "logiqa_train.txt", "logiqa_eval.txt", "logiqa_test.txt", "public_notice_records.jsonl")
FORMAT_VERSION = 6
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


def error_sources():
    """实际错答按规格校验，未采集错答也可从公开标注独立构建。"""
    for size in ("s", "m"):
        path = RAW / f"dpo_{size}_verified_errors.jsonl"
        if path.exists():
            parent = ROOT / load_config(ROOT / DPO_CONFIG, size)["parent_checkpoint"]
            if not parent.is_file():
                raise ValueError(f"无法核验 {path}，缺少对应 SFT 权重 {parent}")
            yield size, path, parent


def verified_errors():
    sources = list(error_sources())
    if not sources:
        return
    answers = set()
    for case in chain(table_candidates(RAW, None, both_directions=True), revision_candidates(RAW, None)):
        expected = case["expected"]
        if isinstance(expected, dict):
            expected = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
        answers.add((case["source_ref"], case["group"], prompt_hash(case["messages"]), expected, case["task"]))
    for size, path, parent in sources:
        fingerprint = sha256_file(parent)
        for row in json_rows(path):
            if row["checkpoint_sha256"] != fingerprint or row.get("model_size") != size:
                raise ValueError(f"旧错答与当前权重不符，请重跑 bash scripts/dpo.sh collect {size}")
            if row["source"] not in SOURCES or row.get("source_sha256") != SOURCES[row["source"]]:
                raise ValueError(f"错答的原始数据指纹不匹配，请重跑 bash scripts/dpo.sh collect {size}")
            key = (row["source_ref"], row["group"], prompt_hash(row["messages"]), row["chosen"], row["task"])
            if row["group"].startswith("tableqa:") and not 6 <= record_bucket(row["group"]) < 30:
                continue
            if key in answers and row["stop_reason"] in ("<|end|>", "<|eos|>"):
                yield dict(row, source=f"{size}_verified_errors", negative_type="recorded_error")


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
    if numeric_preference(row):
        return "数学计算"
    if domain == "math":
        return None
    if domain in {"code", "role", "novel"}:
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


def public_records(raw):
    for i, row in enumerate(json_rows(raw / "minimind_dpo.jsonl"), 1):
        yield dict(row, source="minimind", source_ref=str(i))
    for source, ref, row in public_pairs(raw):
        yield dict(row, source=source, source_ref=ref)


def record_rows(raw):
    # 直接重建偏好对。表格和公告仍与 SFT 按原记录分组。
    for row in chain(table_pairs(), record_pairs()):
        if 4 <= record_bucket(row["group"]) < 30:
            yield row
    for row in chain(annotated_table_pairs(raw), state_pairs(raw), edit_pairs(raw)):
        if row["source"] == TABLEQA and not 4 <= record_bucket(row["group"]) < 30:
            continue
        if row["source"] == FCGEC:
            if not explicit_replacement(row):
                continue
            row["task"] = "多轮改稿"
        yield dict(row, source="annotated_" + row["source"])


def all_records(raw):
    yield from verified_errors()
    yield from verified_rows(raw)
    yield from record_rows(raw)
    yield from public_records(raw)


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


def screened_rows(records, blocked, groups, discarded, guard, templates):
    for row in records:
        source = row["source"]
        reasons = discarded[source]
        try:
            row.update(unpack(row))
        except ValueError as error:
            reasons[str(error)] += 1
            continue
        original = row.pop("original_prompts", ())
        prompts = [m["content"] for m in row["messages"] if m["role"] == "user"] + list(original)
        if (row.get("group") in groups or any(normalized(t) in blocked or guard.hits(canonical(t))
                                             for t in prompts)):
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
        if row["task"] == "数学计算":
            key = canonical(original[0] if original else prompts[-1])
            if DIGITS.sub("@", key) in templates:
                reasons["heldout_template"] += 1
                continue
        grouped = row.get("group", "").startswith(("tableqa:", "event-venue:", "rail:"))
        if grouped and not 4 <= record_bucket(row["group"]) < 30:
            reasons["heldout_group"] += 1
            continue
        row["category"] = category(row)
        # 同一个原始问题的多个负例始终在同一个分区。
        # 同一训练来源也用于预训练或 SFT 时，其派生题不充当独立验证题。
        split = split_for(row) if source in PUBLIC else "train"
        if grouped:
            split = "validation" if record_bucket(row["group"]) < 6 else "train"
        yield split, row


def encoded_candidates(records, tokenizer, discarded, limit):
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
            elif prefix + max(len(a), len(b)) > limit:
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
    unique = {}
    for _, row in representatives.values():
        key = prompt_hash(row["messages"])
        if key in unique:
            discarded[row["source"]]["alternative"] += 1
        else:
            unique[key] = row
    return list(unique.values())


def publish(staged, evaluation, limit):
    blocked, groups = evaluation_keys(evaluation)
    tokenizer, _ = load_sft_tokenizer(TOKENIZER)
    discarded = defaultdict(Counter)
    for row in general_rows(blocked.copy()):
        turns, error = _conversation(row["messages"])
        if not error and is_validation(dialogue_digest(turns)):
            blocked.update(user_keys(row["messages"]))
    guard, templates = protected_questions(ROOT)
    records = screened_rows(all_records(RAW), blocked, groups, discarded, guard, templates)
    candidates = list(encoded_candidates(records, tokenizer, discarded, limit))
    heldout = validation_histories(candidates)
    selected = select_pairs(candidates, discarded)
    counts = Counter()
    by_source = defaultdict(Counter)
    by_task = defaultdict(Counter)
    by_category = defaultdict(Counter)
    by_reason = defaultdict(Counter)
    with ExitStack() as stack:
        writers = {split: stack.enter_context((staged / f"{split}.jsonl").open("w", encoding="utf-8"))
                   for split in SPLITS}
        for row in selected:
            split = "validation" if prompt_hash(row["messages"]) in heldout else "train"
            writers[split].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[split] += 1
            by_source[row["source"]][split] += 1
            by_task[row["task"]][split] += 1
            by_category[row["category"]][split] += 1
            by_reason[row["negative_type"]][split] += 1
    for split in SPLITS:
        if not counts[split] or not any(by_source[name][split] for name in PUBLIC):
            raise ValueError(f"共享 DPO {split} 缺少通用偏好对")
    missing = [name for name in TARGETS if not by_category[name]["train"]]
    if missing:
        raise ValueError(f"共享偏好集缺少训练类别 {missing}")
    return {"counts": counts, "source_counts": by_source, "task_counts": by_task,
            "category_counts": by_category, "target_percent": TARGETS, "negative_types": by_reason,
            "excluded_by_reason": discarded,
            "files_sha256": {split: sha256_file(staged / f"{split}.jsonl") for split in SPLITS}}


def main():
    if not TOKENIZER.is_file():
        raise FileNotFoundError("请先完成分词与编码")
    missing = [name for name in RECORD_FILES if not (RAW / name).is_file()]
    if missing:
        raise FileNotFoundError(f"请运行下载脚本准备预训练和 --sft 文件，缺少 {missing}")
    files = [minimind_source(), *download_public(RAW)]
    for name, expected in SOURCES.items():
        if sha256_file(RAW / name) != expected:
            raise ValueError(f"偏好原始数据校验失败：{name}")
    evaluation = sorted((ROOT / "data/eval").glob("*.jsonl"))
    for path in (ALIGNMENT / "heldout.jsonl", ALIGNMENT.parent / "sft_dialogues/evaluation.jsonl"):
        if path.is_file():
            evaluation.append(path)
    files.extend([*evaluation, TOKENIZER, RAW / "sft_heldout.parquet", RAW / "eval_tasks.parquet",
                  RAW / "sft_small.parquet", Path(__file__), Path(__file__).with_name("verified.py"),
                  Path(__file__).with_name("pairs.py"), Path(__file__).parents[1] / "prepare.py",
                  Path(__file__).with_name("data.py"), Path(__file__).parents[1] / "sources/math.py",
                  Path(__file__).parents[1] / "sources/dialogue.py",
                  Path(__file__).parents[1] / "sources/structured.py",
                  Path(__file__).parents[1] / "sft/multitask.py",
                  Path(__file__).parents[1] / "sft/prepare_data.py"])
    for _, path, parent in error_sources():
        files.extend([path, parent])
    pretrain = json.loads((ROOT / "configs/pretrain.json").read_bytes())
    limit = min(pretrain[size]["sequence_length"] for size in ("s", "m"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT) + ".lock"):
        settings = {"format_version": FORMAT_VERSION, "max_seq_len": limit,
                    "inputs_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in files},
                    "record_files_sha256": {name: sha256_file(RAW / name) for name in RECORD_FILES}}
        manifest_path = OUTPUT / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
        if any(manifest.get(k) != v for k, v in settings.items()):
            with TemporaryDirectory(prefix=".dpo-shared-", dir=OUTPUT.parent) as temporary:
                staged = Path(temporary)
                manifest = {**settings, **publish(staged, evaluation, limit)}
                (staged / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                OUTPUT.mkdir(exist_ok=True)
                for name in ("train.jsonl", "validation.jsonl", "manifest.json"):
                    (staged / name).replace(OUTPUT / name)
        for split, digest in manifest["files_sha256"].items():
            if sha256_file(OUTPUT / f"{split}.jsonl") != digest:
                raise ValueError(f"共享 DPO 数据校验失败：{split}")
    print(json.dumps({k: manifest[k] for k in ("counts", "category_counts")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
