"""下载固定版本的 COIG-P 和 HH-RLHF 中文翻译训练文件，并统一偏好对角色。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from filelock import FileLock
import pyarrow.parquet as pq

from src.pretraining.data import sha256_file
from .prepare_dpo import prompt_hash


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
