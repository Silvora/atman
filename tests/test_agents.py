"""单轮工具路由、会话隔离和推理预算。测试不依赖模型权重。"""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from src.agents.calculator import CALCULATOR, call_text, message, parse_call
from src.agents.inference import ContextOverflow, fit_history
from src.agents.registry import Registry, ToolError
from src.agents.runtime import Agent


ROOT = Path(__file__).resolve().parents[1]


def chat(messages):
    return {"answer": "普通回复", "stopped": True, "stop_reason": "<|end|>"}


class AgentTests(unittest.TestCase):
    def test_calculation_without_weights(self):
        a = Agent("s", checkpoint="missing.pt")
        for question, answer in [
            ("计算 17×23，只写数字", "391"), ("请用计算器算 (35+7)÷6", "7"),
            ("128 + 256 等于多少？", "384"), ("-3 * (5-2)", "-9"),
            ("0.1+0.2", "0.3"), ("-1/8", "-0.125"), ("1/3", "1/3"),
            ("（7＋5）÷2", "6"), ("每个文具盒12元，买了3个，一共多少元？", "36 元"),
            ("单价12.50元，数量3件", "37.5 元"),
        ]:
            with self.subTest(question=question):
                result = a.ask(question)
                self.assertEqual((result["status"], result["answer"]), ("ok", answer))
                self.assertEqual(result["tool_call"]["tool"], "calculator")
        self.assertIsNone(a.generate.model)

    def test_chat_and_json_do_not_execute(self):
        registry = Mock()
        generate = Mock(return_value={"answer": call_text("5+1"), "stopped": True, "stop_reason": "<|end|>"})
        a = Agent(generate=generate, registry=registry)
        for q in ["你好", "2026-12-15", "2026/12/15", "010-12345678", "017", "订单号017，取餐号023。",
                  "请解释「17*23」", "“17*23”", call_text("2+2"), "计算机是什么？",
                  "余座 3，编号 192。还有几个空座？只写数字。"]:
            self.assertEqual(a.ask(q)["route"], "chat", q)
        generate.return_value["stopped"] = False
        self.assertEqual(a.ask("测试")["status"], "truncated")
        registry.execute.assert_not_called()

    def test_session_isolation_and_expiration(self):
        a, b = Agent(generate=chat), Agent(generate=chat)
        question = "算总价，每件 12 元"
        self.assertEqual(a.ask(question)["status"], "clarify")
        self.assertEqual(b.ask("3 件")["route"], "chat")
        self.assertEqual(a.ask("3 件")["answer"], "36 元")
        self.assertEqual(a.ask("4 件")["route"], "chat")
        for cancel in ["取消", "你好", "/cancel"]:
            a.ask(question)
            a.ask(cancel)
            self.assertEqual(a.ask("3 件")["route"], "chat")
        a.ask(question)
        a.reset()
        self.assertFalse(a.history)
        self.assertEqual(a.ask("3 件")["route"], "chat")
        a.ask(question)
        self.assertEqual(a.ask("3 盒")["route"], "clarify")
        for q in ["每件12元，买3件打折后多少元？", "每件12元，买3盒", "买3支笔又退2支，还剩多少支？"]:
            self.assertEqual(a.ask(q)["route"], "clarify", q)

    def test_only_last_real_result_can_be_recalled(self):
        a = Agent(generate=chat)
        question = "上一题的结果是什么？"
        a.ask("17*23")
        reply = a.ask(question)
        self.assertEqual((reply["answer"], reply["stop_reason"]), ("391", "previous_result"))
        self.assertIsNone(reply["tool_call"])
        a.ask("1+2")
        a.ask("换个话题")
        self.assertEqual(a.ask(question)["route"], "chat")
        a.ask("1+2")
        a.reset()
        self.assertEqual(a.ask(question)["route"], "chat")

    def test_allowlist_and_preflight(self):
        r = Registry()
        handle = Mock(return_value="123")
        r.register(replace(CALCULATOR, handle=handle))
        with self.assertRaises(ValueError):
            r.register(CALCULATOR)
        with self.assertRaises(ValueError):
            r.register(replace(CALCULATOR, name="write", read_only=False))
        for args in [{}, {"expression": "2+1", "extra": True}, {"expression": "1÷0"},
                     {"expression": "2**3"}, {"expression": "5//2"}, {"expression": "import os"},
                     {"expression": "1+" * 81 + "2"}]:
            with self.assertRaises(ToolError):
                r.execute("calculator", args)
        self.assertIsNone(parse_call('{"tool":"calculator","arguments":{"expression":"1","expression":"2"}}'))
        with self.assertRaises(ToolError):
            r.execute("unknown", {})
        handle.assert_not_called()
        self.assertEqual(r.execute("calculator", {"expression": "120+3"}), "123")
        handle.assert_called_once()

    def test_errors_do_not_return_invented_answers(self):
        a = Agent(generate=Mock(side_effect=AssertionError("不应调用模型")))
        for q, code in [("1/0", "division_by_zero"), ("5/(2-2)", "division_by_zero"),
                        ("1+2)", "invalid_arguments"), ("2**4", "invalid_arguments")]:
            self.assertEqual(a.ask(q)["stop_reason"], code)
        release = Event()
        try:
            for handler, code in [(lambda _: release.wait(1), "timeout"),
                                  (lambda _: call_text("1+2"), "invalid_result"),
                                  (lambda _: 1/0, "tool_failed")]:
                r = Registry(timeout=0.05)
                r.register(replace(CALCULATOR, handle=handler))
                a.registry = r
                self.assertEqual(a.ask("2+3")["stop_reason"], code)
        finally:
            release.set()

    def test_token_budget_drops_whole_turns(self):
        tokenizer = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=[1] * len(text)))
        ids = {f"<|{key}|>": i for i, key in enumerate(["bos", "end", "system", "user", "assistant"])}
        history = [message("system", "S"), message("user", "甲"), message("assistant", "乙"),
                   message("user", "丙"), message("assistant", "丁"), message("user", "问")]
        self.assertEqual(fit_history(history, tokenizer, ids, 14), [history[0], *history[3:]])
        self.assertEqual(fit_history(history, tokenizer, ids, 13), [history[0], history[-1]])
        with self.assertRaises(ContextOverflow):
            fit_history(history, tokenizer, ids, 7)

    def test_cli_piped_json(self):
        result = subprocess.run(["bash", str(ROOT / "scripts/agent.sh"), "s", "--json"],
                                input="算总价，每件12元\n3件\n/reset\n1+2\n/quit\n", text=True,
                                capture_output=True, check=True, cwd=ROOT.parent)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([r["answer"] for r in rows], ["需要买几件？", "36 元", "3"])
        self.assertEqual(len({r["request_id"] for r in rows}), 3)

    def test_chat_regression(self):
        registry = Mock()
        for path in sorted((ROOT / "data/eval").glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if "actions" in row:
                    # 工具题要求主动调用，和本测试的普通对话「不得误触发」目标相反。
                    continue
                a = Agent(generate=chat, registry=registry)
                for turn in row.get("messages", []):
                    if turn["role"] == "user":
                        reply = a.ask(turn["content"])
                        if row.get("category") in {"基础算术", "算术"}:
                            # 未提供算式的复杂应用题允许请求澄清，不能自行拼接数字。
                            self.assertIn(reply["route"], ("chat", "clarify"), row["id"])
                        else:
                            self.assertEqual(reply["route"], "chat", row["id"])
        registry.execute.assert_not_called()
