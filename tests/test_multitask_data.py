import hashlib
from io import BytesIO
import json
import unittest

from src.alignment.multitask_data import natural_candidate
from src.alignment.prepare_minimind import write_train


class MultitaskDataTest(unittest.TestCase):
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
