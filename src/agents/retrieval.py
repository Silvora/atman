"""本地向量召回：无权重时用稀疏 TF-IDF，也可以复用 Atman 词向量。"""

from collections import Counter
from math import log, sqrt
import re


def features(text):
    # 与关键词通道的中文二元词不同：保留单字和英文子词，对分隔符与拼写变化更宽容。
    for token in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.casefold()):
        if token not in "的是吗我有了和请个在为":
            yield token
        if token.isalpha() and token.isascii() and len(token) >= 5:
            for i in range(len(token) - 2):
                yield "#" + token[i:i+3]


class SparseVectors:
    mode = "tfidf"

    def __init__(self, rows):
        counts = Counter()
        for row in rows:
            counts.update(set(features(row.text)))
        self.idf = {k: 1 + log((1 + len(rows)) / (1 + n)) for k, n in counts.items()}
        self.vectors = [self.encode(row.text) for row in rows]

    def encode(self, text):
        weights = {k: (1 + log(n)) * self.idf.get(k, 1) for k, n in Counter(features(text)).items()}
        norm = sqrt(sum(w*w for w in weights.values())) or 1
        return {k: w / norm for k, w in weights.items()}

    def scores(self, text):
        query = self.encode(text)
        return [sum(query[k] * row[k] for k in sorted(query.keys() & row.keys())) for row in self.vectors]


class AtmanEncoder:
    """只复制和归一化 CPU 词向量表，不实例化语言模型或载入优化器。"""

    def __init__(self, checkpoint):
        import numpy as np
        import torch
        from ..alignment.data import load_sft_tokenizer
        from ..pretraining.data import sha256_file
        from ..utils.generation import TOKENIZER

        try:
            state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
            if state["tokenizer_sha256"] != sha256_file(TOKENIZER):
                raise ValueError("检索权重与当前分词器不匹配。")
            table = state["model"]["token_embedding.weight"].detach().float().numpy().copy()
        except (KeyError, RuntimeError, AttributeError, TypeError) as exc:
            raise ValueError("请使用本地 Atman 模型的 best.pt 作为检索权重。") from exc
        self.tokenizer, _ = load_sft_tokenizer(TOKENIZER)
        if table.ndim != 2 or table.shape[0] != self.tokenizer.get_vocab_size() or not np.isfinite(table).all():
            raise ValueError("检索词向量的维度或数值异常。")
        table -= table.mean(axis=0)
        self.table = table / np.maximum(np.linalg.norm(table, axis=1, keepdims=True), 1e-8)

    def encode(self, text):
        import numpy as np

        ids = self.tokenizer.encode(text.casefold(), add_special_tokens=False).ids
        vector = self.table[ids].sum(axis=0)
        return vector / max(float(np.linalg.norm(vector)), 1e-8)


class DenseVectors:
    mode = "atman"

    def __init__(self, rows, encoder):
        import numpy as np

        self.encoder = encoder
        self.vectors = np.array([encoder.encode(row.text) for row in rows], dtype=np.float32)

    def scores(self, text):
        if not len(self.vectors):
            return []
        return (self.vectors @ self.encoder.encode(text)).tolist()
