"""覆盖模型决策、权限、团队交接和本地任务恢复，不使用训练权重或外网。"""

from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from src.agents.agent import Agent, build_registry
from src.agents.planning import SEARCH, FETCH
from src.api.server import Sessions
from src.harness.inference import Inference
from src.harness.registry import Registry, ToolError
from src.harness.session import SessionCache, TaskStore
from src.agents.calculator import call_text
from src.harness.tools.calculator import CALCULATOR


def reply(text, stopped=True, tokens=20):
    return {"answer": text, "stopped": stopped, "stop_reason": "end", "generated_tokens": tokens}


class AutonomyTests(unittest.TestCase):
    def test_model_receives_results_and_corrects_arguments(self):
        generate = Mock(side_effect=[
            reply(call_text("6/0")), reply(call_text("6*3")),
            reply('{"tool":"convert","arguments":{"value":"18","from":"米","to":"厘米"}}'),
            reply('{"finish":true}')])
        agent = Agent(generate=generate)
        result = agent.ask("/auto 六段三米长的绳子共多少厘米？")
        self.assertEqual(result["answer"], "1800 厘米")
        self.assertEqual([s["source"] for s in result["steps"]], ["model", "model"])
        self.assertEqual(result["usage"], {"attempts": 3, "decisions": 4, "tokens": 80, "recoveries": 1})
        prompts = [call.args[0][-1]["content"] for call in generate.call_args_list]
        self.assertIn("division_by_zero", prompts[1])
        self.assertIn("6/0", prompts[1])
        self.assertIn('"result":"18"', prompts[2])
        self.assertFalse(agent.history)
        self.assertEqual(agent.runtime.store.list(), [])

    def test_denied_even_if_enabled_and_malformed_calls_do_not_execute(self):
        for answer, reason in [
            (reply('{"tool":"mcp.web.fetch","arguments":{"url":"https://example.org/"}}'), "forbidden"),
            (reply('{"tool":"calculator","tool":"calculator","arguments":{"expression":"3+4"}}'), "invalid_call"),
            (reply('{"finish":true}'), "invalid_call"),
            (reply('{"tool":"calculator","arguments":{"expression":"2+3"},"role":"admin"}'), "invalid_call"),
            (reply(call_text("3+4"), False), "truncated_call"),
            (reply(call_text("8+4")), "mismatched_call"),
            (reply(call_text("3+4"), tokens=129), "model_limit"),
        ]:
            with self.subTest(reason=reason):
                registry = Mock()
                registry.names.return_value = ("calculator", FETCH)
                model = Mock(return_value=answer)
                out = Agent(generate=model, registry=registry).ask("/auto 3+4")
                self.assertEqual(out["stop_reason"], reason)
                self.assertLessEqual(model.call_count, 3)
                registry.execute.assert_not_called()
                self.assertNotIn("https://", json.dumps(out))

    def test_repeated_calls_and_token_cap(self):
        model = Mock(return_value=reply(call_text("2+3")))
        out = Agent(generate=model).ask("/auto 加起来再乘二")
        self.assertEqual(out["stop_reason"], "repeated_call")
        self.assertEqual(out["usage"]["attempts"], 1)
        model = Mock(side_effect=[reply(call_text(f"{i}+1"), tokens=128) for i in range(4)])
        out = Agent(generate=model).ask("/auto 多次计算")
        self.assertEqual(out["stop_reason"], "model_limit")
        self.assertEqual(out["usage"]["tokens"], 512)
        self.assertEqual(model.call_count, 4)

    def test_bound_adapter_uses_request_limit_and_cancellation(self):
        model = Inference(device="cpu")
        generate = partial(model, limit=40, cancel=None)
        with patch.object(Inference, "__call__", return_value=reply(call_text("3+4"))) as call:
            self.assertEqual(Agent(generate=generate).ask("/auto 3+4")["answer"], "7")
            self.assertEqual(call.call_args.kwargs["limit"], 40)
            self.assertFalse(call.call_args.kwargs["cancel"].is_set())

    def test_no_weights_required_for_local_tools(self):
        a = Agent(checkpoint="missing.pt")
        self.assertEqual(a.ask("/auto 1+2")["stop_reason"], "inference_error")
        self.assertEqual(a.runtime.store.list(), [])
        self.assertEqual(a.ask("/team 12*3 | 上一步米换算成厘米")["answer"], "1. 36\n2. 3600 厘米")


class CoordinationTests(unittest.TestCase):
    def test_review_and_handoff(self):
        result = Agent().ask("/team 3/2 | 上一步公里换算成米 | 今天星期几")
        self.assertEqual(result["status"], "ok")
        self.assertEqual([s["role"] for s in result["steps"]], ["math", "units", "clock"])
        self.assertEqual(result["steps"][1]["result"], "1500 米")
        self.assertEqual(sum(e["event"] == "verified" for e in result["events"]), 3)
        self.assertEqual(Agent().ask("/team 2+3 | /read a.md")["stop_reason"], "forbidden")

    def test_reviewer_blocks_wrong_result(self):
        registry = Registry()
        handle = Mock(return_value="77")
        registry.register(replace(CALCULATOR, handle=handle))
        result = Agent(registry=registry).ask("/team 2+3 | 上一步+4")
        self.assertEqual(result["stop_reason"], "review_failed")
        self.assertEqual(result["steps"], [])
        handle.assert_called_once()

    def test_failed_link_changes_only_implicit_search_plan(self):
        registry = Mock()
        registry.names.return_value = (SEARCH, FETCH)
        items = [{"title": "项目", "url": "https://example.org/" + str(i),
                  "source": "GitHub", "snippet": "简介"} for i in range(2)]
        raw = json.dumps({"items": items, "failed": []})
        for prompt, expected in [("/plan 搜索 项目", "plan_complete"),
                                 ("/plan 搜索 项目 | 读取第1条 | 摘要", "fetch_failed")]:
            registry.execute.side_effect = [raw, ToolError("fetch_failed", "访问失败"), "项目发布记录包含文档。"]
            result = Agent(registry=registry).ask(prompt)
            self.assertEqual(result["stop_reason"], expected)
            if expected == "plan_complete":
                self.assertEqual(result["steps"][1]["arguments"]["url"], items[1]["url"])
                self.assertEqual(result["usage"]["recoveries"], 1)
            else:
                self.assertEqual(result["usage"]["recoveries"], 0)

    def test_local_retry_once_and_external_no_persistence(self):
        registry = Registry()
        handle = Mock(side_effect=[ToolError("tool_failed", "失败"), "5"])
        registry.register(replace(CALCULATOR, handle=handle))
        result = Agent(registry=registry).ask("/plan 2+3")
        self.assertEqual(result["answer"], "5")
        self.assertEqual(result["usage"]["attempts"], 2)
        store = Mock()
        out = Agent(tasks=store).ask("/pause /read notes.md")
        self.assertEqual(out["stop_reason"], "invalid_plan")
        store.acquire.assert_not_called()


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tasks.db"

    def agent(self, size="s", owner="a", **kwargs):
        return Agent(size, tasks=TaskStore(size, owner, self.path), **kwargs)

    def test_persistent_resume_without_replay_and_ownership(self):
        result = self.agent().ask("/pause 1/3 | 上一步*6 | 上一步+1")
        self.assertEqual(result["status"], "paused")
        key = result["task_id"]
        for a in (self.agent(owner="b"), self.agent(size="m")):
            self.assertEqual(a.ask("/resume " + key)["stop_reason"], "task_missing")
        registry = build_registry()
        with patch.object(registry, "execute", wraps=registry.execute) as execute:
            resumed = self.agent(registry=registry).ask("/resume " + key)
            self.assertEqual(resumed["answer"], "3")
            self.assertEqual(resumed["usage"]["attempts"], 3)
            self.assertEqual(execute.call_count, 2)
        self.assertEqual(self.agent().ask("/resume " + key)["stop_reason"], "task_missing")

    def test_no_accidental_selection_or_duplicate_resume(self):
        a = self.agent()
        key = a.ask("/pause 2+3 | 上一步*3")["task_id"]
        a.ask("/pause 1+2 | 上一步*3")
        self.assertEqual(a.ask("/resume")["stop_reason"], "task_selection")
        self.assertIn(key, a.ask("/tasks")["answer"])
        store = a.runtime.store
        _, lease, state = store.acquire(key)
        self.assertEqual(self.agent().ask("/resume " + key)["stop_reason"], "task_busy")
        store.save(key, lease, state, pause=True)
        self.assertEqual(a.ask("/discard " + key)["status"], "ok")
        self.assertEqual(a.ask("/resume")["answer"], "9")

    def test_cancel_auto_resumes_at_next_decision(self):
        event = Event()
        def interrupt(messages):
            event.set()
            raise InterruptedError
        calls = iter([reply(call_text("2*4")), None])
        def generate(messages):
            return next(calls) or interrupt(messages)
        pending = self.agent(generate=generate).ask("/auto 两个四再加五", cancel=event)
        self.assertEqual(pending["status"], "paused")
        generate = Mock(side_effect=[reply(call_text("8+5")), reply('{"finish":true}')])
        done = self.agent(generate=generate).ask("/resume")
        self.assertEqual(done["answer"], "13")
        self.assertEqual(done["usage"]["attempts"], 2)
        self.assertIn('"result":"8"', generate.call_args_list[0].args[0][-1]["content"])

    def test_explicit_team_and_auto_pause(self):
        result = self.agent().ask("/pause /team 12*3 | 上一步米换算成厘米")
        self.assertEqual(result["status"], "paused")
        self.assertEqual(self.agent().ask("/resume")["answer"], "1. 36\n2. 3600 厘米")
        model = Mock(side_effect=[reply(call_text("2*3")), reply('{"finish":true}')])
        self.assertEqual(self.agent(generate=model).ask("/pause /auto 两个三是多少")["status"], "paused")
        self.assertEqual(self.agent(generate=model).ask("/resume")["answer"], "6")

    def test_cache_capacity_and_expiration(self):
        cache = SessionCache(capacity=1, ttl=10)
        a = self.agent()
        with patch("src.harness.session.monotonic", return_value=5):
            cache.keep("a", a)
            cache.keep("b", a)
        self.assertIsNone(cache.find("a", "s"))
        self.assertIsNone(cache.find("b", "m"))
        self.assertIs(cache.find("b", "s"), a)
        with patch("src.harness.session.monotonic", return_value=16):
            cache.expire()
        self.assertIsNone(cache.find("b", "s"))

    def test_storage_error_is_not_reported_as_inference_error(self):
        store = TaskStore("s", path=self.path.parent)
        self.assertEqual(Agent("s", tasks=store).ask("/tasks")["stop_reason"], "task_store")

    def test_web_across_sessions_and_cancel(self):
        def ask(server, prompt, key="a", session=None):
            return server.chat({"model": "s", "memory_key": key * 64, "prompt": prompt,
                                "id": uuid4().hex, "session": session})

        with patch("src.api.server.TASKS", self.path):
            first = Sessions()
            status, pending = ask(first, "/pause 2+3 | 上一步*3")
            self.assertEqual(status, 200)
            self.assertEqual(ask(first, "/tasks", "b", pending["session"])[0], 410)
            second = Sessions()
            self.assertEqual(ask(second, "/resume", "b")[1]["stop_reason"], "task_missing")
            self.assertEqual(ask(second, "/resume")[1]["answer"], "15")
            def stop(messages, *, limit, cancel):
                cancel.set()
                raise InterruptedError()
            second.models["s"] = stop
            status, out = ask(second, "/auto 2+3")
            self.assertEqual((status, out["status"]), (200, "paused"))
            self.assertEqual(ask(second, "/discard " + out["task_id"])[0], 200)
