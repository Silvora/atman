import json
import unittest

from src.alignment.evaluate import SUITE, evaluate_dialogues, exact_answer, summarize


class MultiTaskEvalTests(unittest.TestCase):
    def test_json_and_open_questions(self):
        case = {"expected": {"a": 1, "b": "x"}}
        self.assertTrue(exact_answer(case, ' {"b":"x", "a":1}\n'))
        self.assertFalse(exact_answer(case, '{"b":"x", "a":true}'))
        self.assertFalse(exact_answer(case, '{"a":9,"a":1,"b":"x"}'))
        self.assertIsNone(exact_answer({"rubric": "请人工检查答案"}, "任意回答"))

    def test_content_and_stopping_are_independent(self):
        report = summarize([{"correct": True, "stopped": False}, {"correct": None, "stopped": True}])
        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["correct_and_stopped"], 0)
        self.assertEqual(report["stopped"], 1)
        self.assertEqual(report["objective_cases"], 1)

    def test_heldout_ids_and_scoring_targets(self):
        rows = [json.loads(line) for line in SUITE.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        for row in rows:
            self.assertNotEqual("expected" in row, "rubric" in row)
            self.assertEqual(row["messages"][-1]["role"], "user")

    def test_dialogue_carries_the_model_reply_even_when_wrong(self):
        case = {"turns": [{"user": "第一项", "expected": "012"},
                          {"user": "第二项", "expected": "034"}]}
        calls = []

        def generate(requests):
            request, = requests
            calls.append(request["messages"])
            answer = "999" if len(calls) == 1 else "034"
            return [{**request, "answer": answer, "stopped": True,
                     "correct": exact_answer(request, answer)}]

        result, = evaluate_dialogues([case], generate)
        self.assertEqual(calls[1][1], {"role": "assistant", "content": "999"})
        self.assertTrue(result["turns"][1]["correct"])
        self.assertFalse(result["correct"])
