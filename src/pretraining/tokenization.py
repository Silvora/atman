"""训练一份 byte-level BPE，并生成供预训练读取的连续 token 文件。"""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock, Timeout

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .data import SPECIAL_TOKENS, SPLITS, iter_documents, prepare_documents, sha256_file


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("分词配置必须是 JSON 对象")
    required = {
        "source", "source_sha256", "text_column", "processed_dir", "tokenized_dir",
        "tokenizer_dir", "vocab_size", "tokenizer_training_bytes", "min_frequency",
        "validation_fraction", "test_fraction", "max_document_chars", "parquet_batch_rows",
    }
    if set(config) != required:
        raise ValueError(f"配置字段有误；缺少 {required - set(config)}，多出 {set(config) - required}")
    for key in ("vocab_size", "tokenizer_training_bytes", "min_frequency", "max_document_chars", "parquet_batch_rows"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} 必须是正整数")
    if not 256 + len(SPECIAL_TOKENS) <= config["vocab_size"] <= 65536:
        raise ValueError("词表必须覆盖全部字节与特殊标记，且适合 uint16 存储")
    for key in ("validation_fraction", "test_fraction"):
        if not isinstance(config[key], (int, float)) or not 0 < config[key] < 1:
            raise ValueError(f"{key} 必须在 0 与 1 之间")
    if config["validation_fraction"] + config["test_fraction"] >= 1:
        raise ValueError("训练集比例必须大于 0")
    expected = config["source_sha256"]
    if expected is not None and (not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected)):
        raise ValueError("source_sha256 必须是 64 位小写摘要；自写测试数据可设 null")
    for key in ("source", "text_column", "processed_dir", "tokenized_dir", "tokenizer_dir"):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(f"{key} 必须是非空字符串")


def train_bpe(database: Path, config: dict) -> tuple[Tokenizer, dict]:
    statistics = {"sampled_documents": 0, "sampled_utf8_bytes": 0, "last_document_truncated": False}

    def training_texts():
        remaining = config["tokenizer_training_bytes"]
        for _, text in iter_documents(database, "train"):
            raw = text.encode("utf-8")
            if len(raw) > remaining:
                raw = raw[:remaining]
                text = raw.decode("utf-8", errors="ignore")
                raw = text.encode("utf-8")
                statistics["last_document_truncated"] = True
            if raw:
                statistics["sampled_documents"] += 1
                statistics["sampled_utf8_bytes"] += len(raw)
                yield text
            remaining -= len(raw)
            if statistics["last_document_truncated"] or remaining == 0:
                break

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(training_texts(), trainer=trainers.BpeTrainer(
        vocab_size=config["vocab_size"], min_frequency=config["min_frequency"],
        special_tokens=SPECIAL_TOKENS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    ))
    if tokenizer.get_vocab_size() != config["vocab_size"]:
        raise ValueError(
            f"实际词表 {tokenizer.get_vocab_size()} 未达到配置的 {config['vocab_size']}；"
            "请增加 tokenizer_training_bytes 或使用更丰富的训练语料。不能直接开始对应规格的预训练。"
        )
    for index, token in enumerate(SPECIAL_TOKENS):
        if tokenizer.token_to_id(token) != index:
            raise ValueError(f"特殊标记编号不符合约定：{token}")
    probes = ["你好，世界！", "Hello, 世界 123.\n第二行\t缩进", "𠀀🙂🌍", " a  b\n", "繁體中文 café"]
    for text in probes:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if 3 in ids or tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"分词器往返或未知标记检查失败：{text!r}")
    return tokenizer, {**statistics, "strategy": "input-order training prefix; not a uniform sample", "roundtrip_samples": probes}


def encode_corpus(database: Path, tokenizer: Tokenizer, destination: Path) -> dict:
    records = {split: {"path": f"{split}.bin", "tokens": 0, "documents": 0} for split in SPLITS}
    digests = {split: hashlib.sha256() for split in SPLITS}
    with ExitStack() as stack:
        handles = {split: stack.enter_context((destination / f"{split}.bin").open("xb")) for split in SPLITS}
        count = 0
        for split, text in iter_documents(database):
            ids = [1, *tokenizer.encode(text, add_special_tokens=False).ids, 2]
            if 3 in ids:
                raise ValueError("正文出现 UNK，停止发布 token 文件")
            payload = np.asarray(ids, dtype="<u2").tobytes()
            handles[split].write(payload)
            digests[split].update(payload)
            records[split]["tokens"] += len(ids)
            records[split]["documents"] += 1
            count += 1
            if count % 10000 == 0:
                print(f"已编码 {count:,} 篇文档", flush=True)
    for split in SPLITS:
        records[split]["sha256"] = digests[split].hexdigest()
    return records


def publish_outputs(paths: dict, staging: dict) -> None:
    # 先移开旧 manifest，最后才发布新 manifest，避免让读者误认中间状态已完成。
    order = ("processed_dir", "tokenizer_dir", "tokenized_dir")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backups = {key: path.with_name(f"{path.name}.previous-{stamp}") for key, path in paths.items()}
    if any(path.exists() or path.is_symlink() for path in backups.values()):
        raise FileExistsError("本次分词的归档路径已经存在")
    moved = []
    published = []
    try:
        for key in reversed(order):
            if paths[key].exists():
                paths[key].rename(backups[key])
                moved.append(key)
        for key in order:
            staging[key].rename(paths[key])
            published.append(key)
    except BaseException:
        # 只撤回本进程实际完成的改名。旧数据从始至终均保留在磁盘上。
        for key in reversed(published):
            paths[key].rename(staging[key])
        for key in reversed(moved):
            backups[key].rename(paths[key])
        raise
    for key in moved:
        print(f"上次分词结果已移至 {backups[key]}", flush=True)


def run(config_path: Path, project_root: Path) -> dict:
    project_root = project_root.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    source = (project_root / config["source"]).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"找不到预训练原始文件：{source}\n先运行 bash scripts/download_data.sh")
    paths = {}
    for key in ("processed_dir", "tokenized_dir", "tokenizer_dir"):
        path = project_root / config[key]
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f"输出路径必须是目录：{path}")
        path = path.resolve()
        protected = (source, config_path.resolve(), Path(__file__).resolve())
        if any(p.is_relative_to(path) for p in protected):
            raise ValueError("输出目录不能包含原始输入文件、配置或程序")
        if any(path.is_relative_to(p) or p.is_relative_to(path) for p in paths.values()):
            raise ValueError("三个输出目录必须互不相同且不能互相嵌套")
        paths[key] = path

    with ExitStack() as stack:
        for path in sorted(paths.values()):
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                stack.enter_context(FileLock(path.with_name(f".{path.name}.writer.lock"), timeout=0))
            except Timeout as exc:
                raise FileExistsError(f"已有进程正在写入 {path}") from exc
        print(f"校验原始文件 SHA-256：{source}（大文件需要读取磁盘，请等待）", flush=True)
        source_sha = sha256_file(source)
        if config["source_sha256"] is not None and source_sha != config["source_sha256"]:
            raise ValueError(f"原始文件 SHA-256 不符，未处理。实际：{source_sha}")
        staging = {
            key: Path(stack.enter_context(TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.building-")))
            for key, path in paths.items()
        }
        database = staging["processed_dir"] / "documents.sqlite3"
        cleaning = prepare_documents(source, database, config)
        print(f"整理完成：{cleaning['split_documents']}。开始训练 BPE。", flush=True)
        tokenizer, sampling = train_bpe(database, config)
        tokenizer_file = staging["tokenizer_dir"] / "tokenizer.json"
        tokenizer.save(str(tokenizer_file))
        tokenizer_sha = sha256_file(tokenizer_file)
        files = encode_corpus(database, tokenizer, staging["tokenized_dir"])
        report = {
            "format_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": config, "source_path": str(source), "source_sha256": source_sha,
            "cleaning": cleaning, "tokenizer_training": sampling,
            "normalization": "CRLF/CR to LF; strip leading/trailing whitespace",
            "split": "SHA256(normalized UTF-8): first 64 bits / 2^64; test then validation then train",
            "deduplication": "exact normalized text only; no near-duplicate or source grouping checks",
            "versions": {name: importlib.metadata.version(name) for name in ("tokenizers", "pyarrow", "numpy")},
        }
        manifest = {
            "format_version": 1, "dtype": "<u2", "vocab_size": tokenizer.get_vocab_size(),
            "tokenizer_sha256": tokenizer_sha,
            "tokenizer_path": os.path.relpath(paths["tokenizer_dir"] / "tokenizer.json", project_root),
            "source_sha256": source_sha,
            "special_tokens": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
            "document_format": "BOS + text + EOS; packed stream permits attention across documents",
            "files": files,
        }
        write_json(staging["processed_dir"] / "report.json", report)
        write_json(staging["tokenizer_dir"] / "metadata.json", {
            "vocab_size": tokenizer.get_vocab_size(), "sha256": tokenizer_sha,
            "special_tokens": manifest["special_tokens"], "training": sampling,
        })
        write_json(staging["tokenized_dir"] / "report.json", report)
        # manifest 随最后一个目录发布；没有它，下游不会把半成品当作完整数据。
        write_json(staging["tokenized_dir"] / "manifest.json", manifest)
        publish_outputs(paths, staging)
        print(f"分词完成，实际 token 数：{ {s: files[s]['tokens'] for s in SPLITS} }", flush=True)
        print(f"分词器：{paths['tokenizer_dir'] / 'tokenizer.json'}", flush=True)
        print(f"数据清单：{paths['tokenized_dir'] / 'manifest.json'}", flush=True)
        return manifest
