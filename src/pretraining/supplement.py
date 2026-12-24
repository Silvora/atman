"""按固定来源构建中文增量。主库优先，留出题只用于排除，原始数据只读。"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import blake2b
import json
import os
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
import unicodedata

from ahocorasick_rs import BytesAhoCorasick, Implementation
from filelock import FileLock
import pyarrow as pa
import pyarrow.parquet as pq

from .data import SPECIAL_TOKENS, normalize_text, sha256_file

ROOT = Path(__file__).resolve().parents[2]
BASE = "pretrain_mini.parquet"
BOOKS = [f"cosmopedia_zh_{i:05d}.parquet" for i in range(3)]
GUARDS = ["ape210k_valid.jsonl", "eval_tasks.parquet", "sft_heldout.parquet",
          "logiqa_eval.txt", "logiqa_test.txt"]
PUNCT = re.compile(r"""[\s，,。！？!?；;：“”‘’"'、#`$]+""")
SENTENCE = re.compile(r"[。！？!?；;\n]+")
NUMBER = re.compile(r"^\s*\d{1,4}[.、．]\s*")


def canonical(text):
    # 仅指纹消除排版差异。保留正负号、小数点等会改变数学含义的符号。
    return PUNCT.sub("", unicodedata.normalize("NFKC", text).lower())


def fingerprint(text):
    return blake2b(text.encode(), digest_size=16).digest()


def anchors(text):
    # 取不重复的长句，只用于定位复用大段正文的版本。
    parts = {s for s in SENTENCE.split(text) if len(s) >= 36}
    return [fingerprint(s) for s in sorted(parts, key=lambda s: (-len(s), s))[:3]]


def logiqa(path):
    for record in path.read_text(encoding="utf-8-sig").strip().split("\n\n"):
        answer, context, question, *choices = record.splitlines()
        if answer not in ("a", "b", "c", "d") or len(choices) != 4:
            raise ValueError(f"LogiQA 格式异常 {path}")
        yield NUMBER.sub("", context), question, choices, answer.upper()


def heldout(root):
    raw = root / "data/raw"
    for name in GUARDS[-2:]:
        for context, question, _, _ in logiqa(raw / name):
            yield context
            yield context + question
    with (raw / GUARDS[0]).open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)["original_text"]
    for path in sorted((root / "data/eval").glob("*.jsonl")):
        for line in path.read_text(encoding="utf8").splitlines():
            for msg in json.loads(line)["messages"]:
                if msg["role"] == "user":
                    yield msg["content"]
    for name in GUARDS[1:3]:
        for row in pq.read_table(raw / name, columns=["messages"]).to_pylist():
            for msg in row["messages"]:
                if msg["role"] == "user":
                    yield msg["content"]


class Guard:
    """短题只查完全相同，长题同时扫描混在段落和答案中的题面。"""

    def __init__(self, prompts):
        self.keys = {canonical(p) for p in prompts if p.strip()}
        long = [s.encode() for s in sorted(self.keys) if len(s) >= 16]
        self.matcher = BytesAhoCorasick(long, implementation=Implementation.ContiguousNFA) if long else None

    def hits(self, key):
        return key in self.keys or bool(self.matcher and self.matcher.find_matches_as_indexes(key.encode()))


def _init_worker(root):
    global guard
    guard = Guard(heldout(root))


def scan_base(job):
    path, group = job
    table = pq.ParquetFile(path).read_row_group(group, columns=["text"], use_threads=False)
    records = bytearray()
    excluded = []
    for text in table.column(0).to_pylist():
        text = normalize_text(text or "")
        key = canonical(text)
        if guard.hits(key):
            excluded.append(fingerprint(key).hex())
        # 固定宽度，避免在进程间传递正文，或为每条记录建立 Python 对象。
        parts = anchors(text)
        records.extend(fingerprint(key) + b"".join(parts).ljust(48, b"\0"))
    return records, excluded


def scan_groups(root, work, workers):
    path = root / "data/raw" / BASE
    count = pq.ParquetFile(path).num_row_groups
    blocked = []
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(root,)) as pool:
        with (work / "base.bin").open("wb") as stream:
            for i, (chunk, hits) in enumerate(pool.map(scan_base, ((path, i) for i in range(count))), 1):
                stream.write(chunk)
                blocked.extend(hits)
                if i % 32 == 0:
                    print(f"主库交叉检查 {i}/{count}", flush=True)
    (work / "blocked.json").write_text(json.dumps(sorted(set(blocked))), encoding="utf8")


HAN = re.compile(r"[一-鿿]")
NOISE = re.compile(r"\ufffd|\x00|https?://|www\.|点击下载|扫码关注|关注公众号|加微信|作为一个AI|作为语言模型|"
                   r"请直接开始撰写|网页摘录|下列提示词|(.{8,24})\1{4}")
MISSING = re.compile(r"如图|看图|图所示|图中|[上下左右]图|如下图|图形如下|根据图片|插图|附图|"
                     r"题目有误|题目存在|无法确定|缺少条件|条件不足|无法解答|信息不足|题意不清|重新审题")
SCIENCE = re.compile(r"数学|定理|方程|几何|物理|化学|生物|细胞|科学|实验|地球|地质|气候|天文|"
                      r"力学|电路|算法|计算机|编程|统计|概率|函数|逻辑|推理|生态|植物|动物|"
                      r"物质|光学|分子|原子|能源|材料|机械|工程|技术|数据结构|数据库|信息系统")
DIGITS = re.compile(r"\d+(?:\.\d+)?")
# 只检查孤立、左右都为纯数字的简单等式，不求值任意字符串或代数表达式。
EQUALITY = re.compile(r"^(\d{1,8}(?:\.\d{1,6})?)([+×÷*/-])(\d{1,8}(?:\.\d{1,6})?)=(-?\d{1,16}(?:\.\d{1,8})?)$")


def incorrect_equation(answer):
    from fractions import Fraction
    for line in answer.splitlines():
        if "=" not in line:
            continue
        line = line.replace(r"\times", "×").replace(r"\div", "÷")
        match = EQUALITY.fullmatch(re.sub(r"[\s$]", "", line))
        if not match:
            continue
        a, op, b, result = match.groups()
        x, y = Fraction(a), Fraction(b)
        if op in "/÷" and not y:
            return True
        if op == "+":
            value = x + y
        elif op == "-":
            value = x - y
        elif op in "*×":
            value = x * y
        else:
            value = x / y
        if value != Fraction(result):
            return True
    return False


def candidates(raw):
    # 统一返回来源、正文、用于去重的题干、领域和初筛原因。只用训练分片。
    for ctx, question, options, answer in logiqa(raw / "logiqa_train.txt"):
        prompt = ctx + "\n" + question
        reason = None
        if not all(option.startswith(letter) for option, letter in zip(options, "ABCD")):
            reason = "option_format"
        elif len(set(canonical(x[2:]) for x in options)) != 4:
            reason = "option_duplicate"
        yield "logiqa", "\n".join([prompt, *options, "答案：" + answer]), prompt, "逻辑", reason

    with (raw / "cmid_zh.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            q, a = normalize_text(row["query"]), normalize_text(row["response"])
            reason = None
            if len(HAN.findall(q)) < 4 or len(HAN.findall(a)) < 8 or len(a) < 55:
                reason = "insufficient_explanation"
            elif MISSING.search(q + a) or (re.search("如下表|下表", q) and "|" not in q):
                reason = "missing_context"
            elif r"\boxed{" not in a or a.count("{") != a.count("}") or a.count("$") % 2:
                reason = "formula_format"
            elif incorrect_equation(a):
                reason = "arithmetic_mismatch"
            yield "cmid", q + "\n\n" + a, q, "数学", reason

    for filename in BOOKS:
        for batch in pq.ParquetFile(raw / filename).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                text = normalize_text(row["text"])
                reason = None
                if row["data_format"] not in ("middle school textbook", "college textbook"):
                    reason = "non_textbook"
                elif not row["score"] >= 0.84:
                    reason = "low_score"
                elif not 500 <= len(text) <= 12000 or len(HAN.findall(text)) < 0.45 * len(text):
                    reason = "length_or_language"
                elif not text.endswith(tuple("。！？.）)”’」』")) or text.count("```") % 2:
                    reason = "incomplete"
                elif re.search(r"^#{0,5}\s*(?:故事|教程：如何|如何成为)|作为一名AI|游戏攻略|产品评测|"
                               r"购买链接|博彩|请参考下图|如图所示|如下图|请在此处|\[插入", text):
                    reason = "off_topic"
                domain = "理工科普" if SCIENCE.search(text[:500]) else "其他教材"
                yield "cosmopedia_zh", text, "", domain, reason


class Index:
    """主库先入索引。增量保留首个合格版本，不把被拒绝样本的指纹写入。"""

    def __init__(self, binary):
        self.base, self.sentences = set(), set()
        self.seen, self.prompts, self.templates = set(), set(), set()
        with binary.open("rb") as f:
            while chunk := f.read(64 * 8192):
                for key, a, b, c in struct.iter_unpack("16s16s16s16s", chunk):
                    self.base.add(key)
                    self.sentences.update((a, b, c))
        self.sentences.discard(bytes(16))

    def check(self, text, question, guard):
        key = canonical(text)
        q = canonical(question)
        if guard.hits(key) or (q and guard.hits(q)):
            return "heldout"
        full, prompt = fingerprint(key), fingerprint(q)
        if full in self.base or (q and prompt in self.base):
            return "base_duplicate"
        if full in self.seen or (q and prompt in self.prompts):
            return "duplicate"
        # 长题仅换数字时只保留一个实例，避免模板把训练集和验证集串起来。
        skeleton = DIGITS.sub("@", q)
        template = fingerprint(skeleton) if len(HAN.findall(skeleton)) >= 14 else None
        if template and template in self.templates:
            return "template"
        parts = anchors(text)
        if sum(s in self.sentences for s in parts) >= 2:
            return "shared_sentences"
        self.seen.add(full)
        self.sentences.update(parts)
        if q:
            self.prompts.add(prompt)
        if template:
            self.templates.add(template)
        return None


def build(root, work):
    raw = root / "data/raw"
    index = Index(work / "base.bin")
    guard = Guard(heldout(root))
    print(f"主库规范化指纹 {len(index.base):,}，留出题面 {len(guard.keys):,}", flush=True)
    counts = {name: Counter() for name in ("cmid", "logiqa", "cosmopedia_zh")}
    domains = Counter()
    schema = pa.schema([(name, pa.string()) for name in ("source", "text", "domain", "license")])
    licenses = {"cmid": "CC-BY-SA-4.0", "logiqa": "未声明", "cosmopedia_zh": "OpenCSG / 见上游说明"}
    path = work / "screened.parquet"
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        rows = []
        for i, (source, text, q, domain, reason) in enumerate(candidates(raw), 1):
            if i % 100000 == 0:
                print(f"已检查 {i:,} 条候选", flush=True)
            if not reason and (NOISE.search(text) or any(t in text for t in SPECIAL_TOKENS)):
                reason = "noise"
            reason = reason or index.check(text, q, guard)
            counts[source][reason or "accepted"] += 1
            if not reason:
                domains[domain] += 1
                rows.append(dict(source=source, text=text, domain=domain, license=licenses[source]))
                if len(rows) >= 1024:
                    writer.write_table(pa.Table.from_pylist(rows, schema))
                    rows.clear()
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema))
    if not all(c["accepted"] for c in counts.values()):
        raise ValueError("部分来源没有合格文档，停止发布")
    return dict(counts=counts, domains=domains, heldout_keys=len(guard.keys),
                base_unique_keys=len(index.base))


def base_exclusions(work):
    """精确命中留出题的主库行优先剔除，余下排版重复只保留首行。"""
    blocked = {bytes.fromhex(x) for x in json.loads((work / "blocked.json").read_text())}
    seen, hits, duplicates = set(), [], []
    with (work / "base.bin").open("rb") as f:
        for i, record in enumerate(iter(lambda: f.read(64), b"")):
            if len(record) != 64:
                raise ValueError("主库指纹损坏")
            key = record[:16]
            if key in blocked:
                hits.append(i)
            elif key in seen:
                duplicates.append(i)
            else:
                seen.add(key)
    return hits, duplicates


def input_hashes(root):
    paths = [root / "data/raw" / name for name in [BASE, *BOOKS, *GUARDS, "cmid_zh.jsonl", "logiqa_train.txt"]]
    paths.extend(sorted((root / "data/eval").glob("*.jsonl")))
    return {str(p.relative_to(root)): sha256_file(p) for p in paths}


def remove_heldout_templates(root, work, report):
    """剔除与留出题只差数字的数学题，保留原始 query 边界，包括换行。"""
    templates = {DIGITS.sub("@", key) for p in heldout(root)
                 if DIGITS.search(key := canonical(p)) and len(HAN.findall(key)) >= 14}
    blocked = set()
    with (root / "data/raw/cmid_zh.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            q = normalize_text(row["query"])
            if DIGITS.sub("@", canonical(q)) in templates:
                blocked.add(q + "\n\n" + normalize_text(row["response"]))
    original = pq.ParquetFile(work / "screened.parquet")
    path = work / "supplement.parquet"
    removed = 0
    with pq.ParquetWriter(path, original.schema_arrow, compression="zstd") as writer:
        for batch in original.iter_batches(2048):
            keep = [text not in blocked for text in batch.column("text").to_pylist()]
            removed += len(keep) - sum(keep)
            writer.write_batch(batch.filter(pa.array(keep)))
    report["counts"]["cmid"]["heldout_template"] = removed
    report["counts"]["cmid"]["accepted"] -= removed
    report["domains"]["数学"] -= removed
    report["supplement_sha256"] = sha256_file(path)


def publish(root, work, report, hashes):
    remove_heldout_templates(root, work, report)
    hits, duplicates = base_exclusions(work)
    if (work / "base.bin").stat().st_size != 64 * pq.ParquetFile(root / "data/raw" / BASE).metadata.num_rows:
        raise ValueError("主库指纹与原始行数不符")
    report.update(base_excluded=hits, base_duplicates=duplicates, inputs=hashes,
                  builder_sha256=sha256_file(Path(__file__)))
    target = root / "data/processed/pretrain_zh"
    target.mkdir(exist_ok=True)
    doc = work / "report.json"
    doc.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    # 报告最后发布。下游核对其声明的文件指纹，拒绝半成品。
    os.replace(work / "supplement.parquet", target / "supplement.parquet")
    os.replace(doc, target / "report.json")
    print("增量各领域保留篇数", report["domains"], flush=True)
    print("审核报告", target / "report.json", flush=True)


def main():
    directory = ROOT / "data/processed"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "pretrain_zh"
    with FileLock(directory / ".pretrain_zh.lock", timeout=0):
        hashes = input_hashes(ROOT)
        if (target / "report.json").exists() and (target / "supplement.parquet").exists():
            old = json.loads((target / "report.json").read_text(encoding="utf8"))
            if (old.get("inputs") == hashes and old.get("builder_sha256") == sha256_file(Path(__file__))
                    and old.get("supplement_sha256") == sha256_file(target / "supplement.parquet")):
                print("复用已核验的中文增量", old["domains"])
                return
        with TemporaryDirectory(dir=directory, prefix=".pretrain-zh-") as tmp:
            work = Path(tmp)
            scan_groups(ROOT, work, min(8, os.cpu_count() or 1))
            publish(ROOT, work, build(ROOT, work), hashes)


if __name__ == "__main__":
    main()
