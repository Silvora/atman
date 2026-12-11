"""下载公开偏好数据，检查对话格式并划分 MiniMind 偏好对。"""

import argparse
import hashlib
import json
import operator
import re
import shutil
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

import pyarrow.parquet as pq
from filelock import FileLock

from ...pretraining.data import sha256_file
from ..data import ROOT, load_sft_tokenizer


REVISION = "312afb4f76391145c6902f765bb51691c09a12f5"
SOURCE_SHA256 = "ee934a8a455ccc99d1334d63e1254dd1d64f497fd067cfcbb71e3043f5b46768"
DATASET = "https://huggingface.co/datasets/jingyaogong/minimind_dataset"
URLS = (
    "https://modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/dpo.jsonl",
    f"{DATASET}/resolve/{REVISION}/dpo.jsonl",
)
RAW = ROOT / "data/raw/minimind_dpo.jsonl"
SPLITS = ("train", "validation")
INTEGER_EQUATION = re.compile(r"([+-]?[0-9]{1,60})\s*([-+*×])\s*([+-]?[0-9]{1,60})\s*=\s*([+-]?[0-9]{1,120})[.!。]?")
OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "×": operator.mul}


def minimind_source():
    """两个站点使用同一 SHA-256 校验，下载中断不会发布残缺文件。"""
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW) + ".lock"):
        if RAW.exists():
            if sha256_file(RAW) != SOURCE_SHA256:
                raise ValueError(f"本地 MiniMind 文件校验失败，请检查 {RAW}")
            return RAW
        failures = []
        for url in URLS:
            with NamedTemporaryFile(dir=RAW.parent, suffix=".part", delete=False) as tmp:
                path = Path(tmp.name)
            try:
                print(f"下载 MiniMind 偏好数据 {url}", flush=True)
                with urlopen(url, timeout=30) as stream, path.open("wb") as output:
                    shutil.copyfileobj(stream, output)
                if sha256_file(path) != SOURCE_SHA256:
                    raise ValueError("SHA-256 校验失败")
                path.replace(RAW)
                return RAW
            except (OSError, ValueError, HTTPException) as error:
                failures.append(f"{url}: {error}")
            finally:
                path.unlink(missing_ok=True)
        raise RuntimeError("MiniMind 数据下载失败\n" + "\n".join(failures))


def messages(raw):
    if not isinstance(raw, list) or not raw:
        raise ValueError("invalid_conversation")
    result = []
    for turn in raw:
        if not isinstance(turn, dict) or turn.get("tools") or turn.get("tool_calls"):
            raise ValueError("invalid_turn")
        role, text = turn.get("role"), turn.get("content")
        if role not in ("user", "assistant", "system") or not isinstance(text, str) or not text.strip():
            raise ValueError("invalid_turn")
        result.append({"role": role, "content": text.replace("\r\n", "\n").replace("\r", "\n")})
    return result


def unpack(record):
    if not isinstance(record, dict):
        raise ValueError("invalid_pair")
    good, bad = record.get("chosen"), record.get("rejected")
    if isinstance(good, list) and isinstance(bad, list):
        chosen, rejected = messages(good), messages(bad)
        if chosen[:-1] != rejected[:-1] or chosen[-1]["role"] != "assistant" or rejected[-1]["role"] != "assistant":
            raise ValueError("different_histories_or_roles")
        history, good, bad = chosen[:-1], chosen[-1]["content"], rejected[-1]["content"]
    else:
        history = messages(record.get("messages"))
    if not history or history[-1]["role"] != "user":
        raise ValueError("invalid_prompt")
    roles = [m["role"] for m in history]
    if roles[0] == "system":
        roles = roles[1:]
    if any(role != ("user", "assistant")[i % 2] for i, role in enumerate(roles)):
        raise ValueError("invalid_prompt")
    if not all(isinstance(answer, str) and answer.strip() for answer in (good, bad)):
        raise ValueError("empty_or_invalid_answer")
    return {"messages": history, "chosen": good, "rejected": bad}


def normal(text):
    # 仅用于判重，实际送入模型的文本保留大小写、换行和代码缩进。
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def prompt_hash(history):
    roles_and_text = [(m["role"], normal(m["content"])) for m in history]
    data = json.dumps(roles_and_text, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def eval_user_texts(files):
    excluded = set()
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            for turn in messages(json.loads(line)["messages"]):
                if turn["role"] == "user":
                    excluded.add(normal(turn["content"]))
    return excluded


def select(row, tokenizer, blocked, seen, max_seq_len):
    history = row["messages"]
    if any(normal(turn["content"]) in blocked for turn in history if turn["role"] == "user"):
        raise ValueError("eval_overlap")
    key = prompt_hash(history)
    if key in seen:
        raise ValueError("duplicate_prompt")
    # MiniMind 中有些“优选”含可直接证伪的算式。只核查整条回复恰为单个整数等式的情形。
    equation = INTEGER_EQUATION.fullmatch(normal(row["chosen"]).replace("−", "-"))
    if equation:
        a, op, b, result = equation.groups()
        if OPERATIONS[op](int(a), int(b)) != int(result):
            raise ValueError("incorrect_chosen_equation")
    texts = [m["content"] for m in history] + [row["chosen"], row["rejected"]]
    encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
    good, bad = encoded[-2].ids, encoded[-1].ids
    if good == bad or row["chosen"].strip() == row["rejected"].strip():
        raise ValueError("identical_answers")
    # BOS、各轮 role + 内容 + end、最后的 assistant。目标另含一个 end；
    # 计算下一个 token 时，模型输入比拼接后的完整序列短 1 个 token。
    prefix = 2 + sum(2 + len(part.ids) for part in encoded[:-2])
    if prefix + max(len(good), len(bad)) > max_seq_len:
        raise ValueError("over_context")
    seen.add(key)
    return key


def prepare(source, tokenizer_path, out, max_seq_len, validation_ratio, eval_files):
    fingerprint = sha256_file(source)
    settings = {
        "format_version": 1,
        "filter_version": 2,
        "source_sha256": fingerprint,
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "max_seq_len": max_seq_len,
        "validation_ratio": validation_ratio,
        "eval_sha256": {f.name: sha256_file(f) for f in eval_files},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out) + ".lock"):
        if out.exists() and any(out.iterdir()):
            old = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            if any(old.get(k) != v for k, v in settings.items()):
                raise ValueError("输入数据或留出题/配置发生变化，请使用新的 --output-dir")
            for name, digest in old["files_sha256"].items():
                if sha256_file(out / name) != digest:
                    raise ValueError(f"已有文件校验失败：{out / name}")
            return old

        tokenizer, _ = load_sft_tokenizer(tokenizer_path)
        excluded, seen = eval_user_texts(eval_files), set()
        threshold = int((1 << 64) * validation_ratio)
        stats = Counter()
        with TemporaryDirectory(dir=out.parent, prefix=".dpo-prepare-") as tmp:
            staging = Path(tmp) / "dataset"
            staging.mkdir()
            with ExitStack() as stack:
                writers = {s: stack.enter_context((staging / f"{s}.jsonl").open("w", encoding="utf-8"))
                           for s in SPLITS}
                with source.open(encoding="utf-8") as rows:
                    for line_number, line in enumerate(rows, start=1):
                        stats["input"] += 1
                        try:
                            record = json.loads(line)
                        except ValueError as error:
                            raise ValueError(f"第 {line_number} 行 JSON 损坏：{source}") from error
                        try:
                            row = unpack(record)
                            key = select(row, tokenizer, excluded, seen, max_seq_len)
                        except ValueError as error:
                            stats[str(error)] += 1
                            continue
                        split = "validation" if int(key[:16], 16) < threshold else "train"
                        # 保留原始行号，方便定位上游偏好标注并审核训练样本。
                        row["source_line"] = line_number
                        writers[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                        stats[split] += 1
            if any(not stats[s] for s in SPLITS):
                raise ValueError(f"需要非空的训练集与验证集，请检查数据及划分参数：{stats}")
            files = {f"{s}.jsonl": sha256_file(staging / f"{s}.jsonl") for s in SPLITS}
            manifest = {**settings, "source_file": source.name, "counts": dict(stats), "files_sha256": files}
            if fingerprint == SOURCE_SHA256:
                manifest["source_url"] = URLS[1]
            (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)
                                                   + "\n", encoding="utf-8")
            if out.is_dir():
                out.rmdir()
            staging.rename(out)
            return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="本地公开偏好对 JSONL，默认自动下载 MiniMind dpo.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "outputs/tokenizer/tokenizer.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/dpo")
    parser.add_argument("--max-seq-len", type=int, default=512, help="任一回答分支超出该模型上下文时跳过整对")
    parser.add_argument("--validation-ratio", type=float, default=0.02)
    args = parser.parse_args()
    if args.max_seq_len < 2 or not 0 < args.validation_ratio < 1:
        parser.error("上下文长度至少为 2，验证比例须在 (0, 1) 内")
    eval_files = sorted((ROOT / "data/eval").glob("*.jsonl"))
    manifest = prepare(args.input or minimind_source(), args.tokenizer, args.output_dir,
                       args.max_seq_len, args.validation_ratio, eval_files)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


# 公开偏好源下载与转换

COIG_REVISION = "f18e147f99abafd7f56aa389a030b49e782a3456"
HH_REVISION = "82fdd2b7f454e62715e0d7d940cafcad081a66fb"
COIG_SHARDS = (
    (74879294, "b4b7bd984cd87cad333f6951dc516c4e961a2ead6059fc54197876852f7cfbf6"),
    (64433839, "039fbcaf7759b003120be6a12d821d1b3acf762024ad5c81eeea3dd29accdf99"),
    (65249970, "d8a04b8b1186cdc3fc576a1c2a32f09d59b8dde2109c66255d03c1cc4952107e"),
    (73033348, "a728a9299c1f9f6f932ec526ed79b28ebadb161ff73d53a93fbe4eb0dd3d295e"),
    (72753517, "563e452dcc9d5066db6c2a45b2d379fe6aa48850088f54bc10324d85049624dc"),
    (72992708, "c197668b96f5ecec84115a687ddcf40735168b08f87d7559f1858a7c11db7799"),
    (114360705, "acaeb1de308dc7933263f08f543c20c5838d53568634d91476ecafc61b268811"),
    (165064381, "408e07baa9db17882cae8938542e67116d6ab8065e42066317491fb7def5b865"),
    (99755557, "4b9c0cad52515ba73c795a0faf8239ecb4765aafa27aad5de43fd9aff9587f8c"),
)


@dataclass(frozen=True)
class SourceFile:
    name: str
    size: int
    sha256: str
    urls: tuple[str, str]


def _files():
    for i, (size, digest) in enumerate(COIG_SHARDS):
        shard = f"train-{i:05d}-of-00009.parquet"
        yield SourceFile(f"dpo_coig_{shard}", size, digest, (
            f"https://modelscope.cn/datasets/m-a-p/COIG-P/resolve/3a47fecdf89bada76c9adf0e413af8564309be3f/data/{shard}",
            f"https://huggingface.co/datasets/m-a-p/COIG-P/resolve/{COIG_REVISION}/data/{shard}",
        ))
    yield SourceFile("dpo_hh_helpful_base_cn_train.jsonl", 43616790,
                     "363f568371fca6df1301ee39b6f3c951377205b996793ebfde0bd5f5e62cb1ed", (
        "https://modelscope.cn/datasets/AI-ModelScope/hh_rlhf_cn/resolve/13a4cce01da30214a67b7c612e77e2b698880cce/helpful_base_cn_train.jsonl",
        f"https://huggingface.co/datasets/dikw/hh_rlhf_cn/resolve/{HH_REVISION}/helpful_base_cn_train.jsonl",
    ))


SOURCES = tuple(_files())


def public_files(raw):
    """包含完整的文件列表，便于合并器记录并校验输入指纹。"""
    return [Path(raw) / file.name for file in SOURCES]


def _download(raw, source):
    target = raw / source.name
    with FileLock(str(target) + ".lock"):
        if target.exists():
            if target.stat().st_size == source.size and sha256_file(target) == source.sha256:
                return target
            raise ValueError(f"文件与固定版本不符：{target}")
        errors = []
        for url in source.urls:
            try:
                with TemporaryDirectory(dir=raw) as directory:
                    staged = Path(directory) / source.name
                    with urlopen(url, timeout=60) as response, staged.open("wb") as tmp:
                        shutil.copyfileobj(response, tmp, length=1024 * 1024)
                    if staged.stat().st_size != source.size or sha256_file(staged) != source.sha256:
                        raise ValueError("下载内容的大小或 SHA-256 不符")
                    staged.replace(target)
                return target
            except (ValueError, OSError, HTTPException) as error:
                errors.append(f"{url}: {error}")
        raise RuntimeError(f"{source.name} 下载失败\n" + "\n".join(errors))


def download_public(raw):
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(lambda source: _download(raw, source), SOURCES))


def public_pairs(raw):
    """每个已发布的训练偏好对均保留其原始行号，通用过滤在合并器中执行。"""
    *coig, hh = public_files(raw)
    roles = {"human": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
    for shard, path in enumerate(coig):
        row_number = 0
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=512):
                for item in batch.to_pylist():
                    row_number += 1
                    history = [{"role": roles.get(m["from"], m["from"]), "content": m["value"]}
                               for m in item["conversations"]]
                    ref = f"shard:{shard}:row:{row_number}:{item['domain']}"
                    if item["chosen"]["from"] != "gpt" or item["rejected"]["from"] != "gpt":
                        raise ValueError(f"COIG-P 助手角色不符：{ref}")
                    yield "coig_p", ref, {"messages": history, "chosen": item["chosen"]["value"],
                                          "rejected": item["rejected"]["value"]}
    with hh.open(encoding="utf-8") as stream:
        for row_number, line in enumerate(stream, 1):
            item = json.loads(line)
            history = [{"role": roles.get(m["role"], m["role"]), "content": m["text"]}
                       for m in item["context"]]
            if item["chosen"]["role"] != "assistant" or item["rejected"]["role"] != "assistant":
                raise ValueError(f"HH-RLHF 中文训练数据助手角色不符：{row_number}")
            first_user = next((m for m in history if m["role"] == "user"), None)
            yield "hh_rlhf_cn_helpful", str(row_number), {
                "group": prompt_hash([first_user]) if first_user else None,
                "messages": history, "chosen": item["chosen"]["text"], "rejected": item["rejected"]["text"],
            }


if __name__ == "__main__":
    main()
