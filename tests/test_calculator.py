"""检查运行时如何执行并回传计算器结果。"""

import unittest

from src.agents.calculator import call_text, message, respond, result_text


class CalculatorTests(unittest.TestCase):
    def test_calculator_runtime_only_executes_a_complete_call(self):
        first = {"answer": call_text("17*23"), "stopped": True}
        final = {"answer": "391", "stopped": True}

        def generate(history):
            if len(history) == 2:
                return first
            self.assertEqual(history[-1], message("tool", '{"result":"391"}'))
            return final

        self.assertEqual(respond("计算 17×23", generate),
                         {**final, "tool_call": {"expression": "17*23", "result": "391"}})
        for plain in ({"answer": "另一个数是多少？", "stopped": True},
                      {"answer": first["answer"], "stopped": False},
                      {"answer": '{"tool":"another","arguments":{"expression":"17*23"}}', "stopped": True}):
            calls = []

            def direct(history):
                calls.append(history)
                return plain

            self.assertEqual(respond("测试", direct), plain)
            self.assertEqual(len(calls), 1)
        self.assertEqual(result_text("2/0"), '{"error":"算式无效"}')
        invalid = respond("测试", lambda _: {"answer": call_text("2/0"), "stopped": True})
        self.assertEqual(invalid["stop_reason"], "invalid_expression")
        self.assertEqual(invalid["tool_call"]["error"], "算式无效")
