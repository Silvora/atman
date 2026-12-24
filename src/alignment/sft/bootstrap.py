"""从原始文件准备共享的多任务语料，正式分词尚未完成时不写缓存。"""
import json

import pyarrow.parquet as pq

from ..data import ROOT
from ..sources import minimind
from ...pretraining.data import sha256_file
from .build_multitask import TOKENIZER_PATH, main as build


def main():
    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError("请等待 bash scripts/train_tokenizer.sh 完成后再准备 SFT")
    raw = ROOT / "data/raw"
    target = raw / "sft_multitask_full_zh.parquet"
    if target.is_file():
        metadata = pq.read_metadata(target).metadata or {}
        manifest = json.loads(metadata.get(b"multitask_manifest", b"{}"))
        if manifest.get("tokenizer_sha256") == sha256_file(TOKENIZER_PATH) and manifest.get("version") == 3:
            print("复用已校验词表的多任务 SFT 数据")
            return
    minimind.prepare(minimind.RAW, minimind.TRAIN)
    build()


if __name__ == "__main__":
    main()
