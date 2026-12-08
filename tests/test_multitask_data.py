import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

from src.alignment.multitask_data import natural_candidate
from src.alignment.full_candidates import _minimind_histories
from src.alignment.multitask_public_structured import labeled_classifications
from src.alignment.prepare_minimind import write_train


class MultitaskDataTest(unittest.TestCase):
    def test_classification_keeps_only_upstream_labels_in_options(self):
        question = "这两个句子的意思相同吗？\n选项：相同，不相同"
        examples = [{"kind": "TextMatching", "input": question, "target": answer}
                    for answer in ("答案：相同", "不相似", "相同，因为意义一致。")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text("\n".join(map(json.dumps, examples)), encoding="utf-8")
            row, = labeled_classifications(path)
        self.assertEqual(row["messages"][-1]["content"], "相同")
        self.assertEqual(row["original_prompt"], question)
        self.assertEqual(row["source_ref"], "0")

    def test_open_text_screen(self):
        def pair(question, answer):
            return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]

        self.assertIsNone(natural_candidate(pair("请将这篇文章概括一下。", "文章说明了热爱劳动的意义。")))
        self.assertIsNone(natural_candidate(pair("为什么会下雨？", "当空气里的水汽凝结成")))
        messages = pair("什么是书签？", "书签用来标记读到的那一页。")
        self.assertEqual(natural_candidate(messages), ("知识解释", messages))

    def test_minimind_training_offsets(self):
        # 训练索引使用规范化消息的字节偏移。记录格式、空白、换行或划分改变都会破坏索引。
        def question(i):
            return {"conversations": [{"from": "human", "value": f" 题{i} "},
                                      {"from": "gpt", "value": " "}, {"from": "model", "value": "答"}]}

        records = [json.dumps(question(i)).encode() for i in range(100)]
        result = BytesIO()
        digest, counts = write_train([b"null", b"invalid", *records], result)
        self.assertEqual(counts, {"invalid": 2, "train": 94, "validation": 6})
        self.assertEqual(digest, "d71ae5fcbdcd757d555d147576a28c364a6de6e7ef39cbc9caee521d94501518")
        self.assertEqual(digest, hashlib.sha256(result.getvalue()).hexdigest())

    def test_later_native_answer_keeps_all_earlier_turns(self):
        turns = []
        for q, a in [("我们来读书吧。", "好的。"), ("书架上有哪些？", "有词典和图册。"),
                     ("我想先看图册。", "可以，请翻开第一页。"), ("什么是书签？", "书签用来标记读到的那一页。")]:
            turns.extend([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
        rows = [row for row, _, _ in _minimind_histories(123, turns)]
        self.assertTrue(any(r["task"] == "知识解释" and r["messages"] == turns
                            and r["source_ref"] == "byte:123:turns:1-8" for r in rows))
