"""解析和评分的单元测试，不写入训练语料。"""

from collections import Counter
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

from src.reasoning.data import group_split, prior_matches
from src.reasoning.rewards import matches, score
from src.reasoning.sources import (JSON_TASK, TASKS, arithmetic, comparison, entity, inference,
                                   reading, urban, word_problem)
from src.reasoning.train import validation_sample


class RLTests(unittest.TestCase):
    def test_arithmetic_preserves_operand_order_and_verifies_label(self):
        name = "rl_add_sub.parquet"
        self.assertEqual(arithmetic("Subtract 4 from 9.", "5", name)["material"], "9-4")
        self.assertIsNone(arithmetic("Subtract 4 from 9.", "13", name))
        self.assertIsNone(arithmetic("9 - -4", "5", name))
        self.assertIsNone(arithmetic("1 divided by 0", "0", "rl_div.parquet"))
        self.assertIsNone(comparison("Which is bigger: 7 or 12?", "7"))
        a = comparison("Which is greater: 7 or 12?", "12")
        b = comparison("Which is smaller: 12 or 7?", "7")
        self.assertEqual(a["group"], b["group"])
        self.assertNotEqual(a["identity"], b["identity"])

    def test_word_problem_rejects_missing_context_and_misaligned_operands(self):
        item = {"question_chinese": "学校有75个篮球，35个排球，把这些球平均分给5个班，每个班分得几个球？",
                "equation": "x=(75+35)/5", "result": "22"}
        self.assertEqual(word_problem(item)["answer"], "22")
        self.assertIsNone(word_problem(dict(item, equation="x=11*2")))
        self.assertIsNone(word_problem(dict(item, result="23")))
        self.assertIsNone(word_problem(dict(item, question_chinese="如图，" + item["question_chinese"])))
        other = word_problem(dict(item, question_chinese=item["question_chinese"].replace("75", "80"),
                                  equation="x=(80+35)/5", result="23"))
        self.assertEqual(other["group"], word_problem(item)["group"])

    def test_entities_reject_unverified_offsets(self):
        self.assertIsNone(entity(dict(tokens=list("北京是中国的首都"), ner_tags=[6] + [0] * 7)))
        row = {"text": "请问，株洲有没有学剑道的地方？", "truelabel": {"LOC": {"株洲": [[3, 4]]}}}
        self.assertEqual(urban(row)["answer"], "株洲")
        self.assertIsNone(urban(dict(row, truelabel={"LOC": {"株洲": [[3, 5]]}})))
        self.assertIsNone(urban(dict(row, truelabel={"CCT": {"株洲": [[3, 4]]}})))

    def test_conversation_uses_original_turns_and_one_unambiguous_label(self):
        lines = ["男：你好。", "女：早上好。"]
        q = dict(question="什么时候？", choice=["上午", "下午"], answer="上午")
        row = reading(lines, q, True)
        self.assertEqual(row["answer"], "A")
        self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant", "user"])
        self.assertEqual(row["messages"][1]["content"], lines[1])
        self.assertIsNone(reading(lines, dict(q, choice=["上午", "上午"]), True))
        self.assertIsNone(reading(lines, dict(q, answer="傍晚"), True))
        self.assertIsNone(inference({"label": "entailment"}))

    def test_exact_correct_and_stop_reward(self):
        tokenizer = Mock()
        tokenizer.decode.return_value = "12"
        self.assertEqual(score(([1, 2], True), tokenizer, ("基础算术", "12")), (1.0, True, True))
        self.assertEqual(score(([1], False), tokenizer, ("基础算术", "12")), (0.0, True, False))
        self.assertEqual(score(([1, 2], True), tokenizer, ("基础算术", "13")), (0.0, False, True))
        self.assertTrue(matches("简单应用题", "1/2", "0.5"))
        for text in ("0.5 0.5", "0.5元", "1/0", "NaN"):
            self.assertFalse(matches("简单应用题", text, "0.5"))
        self.assertFalse(matches("阅读理解", "A 或 B", "A"))
        self.assertFalse(matches("信息提取", "28", "0028"))

    def test_json_rejects_duplicate_keys_extra_fields_and_wrong_types(self):
        gold = '{"人名":["甲","乙"],"地名":[]}'
        self.assertTrue(matches(JSON_TASK, '{"地名": [], "人名":["甲","乙"]}', gold))
        for wrong in ('{"人名":["甲","乙"],"地名":[],"地名":[]}', '{"人名":["乙","甲"],"地名":[]}',
                      '{"人名":"甲乙","地名":[]}', gold + "。", gold[:-1] + ',"多余":[]}'):
            self.assertFalse(matches(JSON_TASK, wrong, gold))

    def test_balanced_validation_and_split(self):
        rows = [([i], (name, "A")) for name in TASKS for i in range(40)]
        subset = validation_sample(rows, 288, 53)
        self.assertEqual(subset, validation_sample(rows, 288, 53))
        self.assertEqual(Counter(e[0] for _, e in subset), dict.fromkeys(TASKS, 32))
        self.assertEqual(len(validation_sample(rows, 500, 53)), len(rows))
        self.assertEqual(group_split("0" * 64), "validation")
        self.assertEqual(group_split("f" * 64), "train")

    def test_prior_matches_distinguishes_operators(self):
        a = arithmetic("Add 7 and 12.", "19", "rl_add_sub.parquet")
        b = arithmetic("12 - 7", "5", "rl_add_sub.parquet")
        with patch("src.reasoning.data.prior_examples", return_value=[["算算12＋7"]]):
            self.assertEqual(prior_matches([Path("example.jsonl")], {"7+12": a, "12-7": b}), {"7+12"})
