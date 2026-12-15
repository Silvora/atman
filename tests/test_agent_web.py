"""网页接口测试只启动临时回环端口，无需权重或 GPU。"""

from http.client import HTTPConnection
import json
from threading import Event, Thread
import unittest
from uuid import uuid4

from src.agents.runtime import Agent
from src.agents.server import allowed_source, make_server


class LocalToolTests(unittest.TestCase):
    def test_time_and_units(self):
        agent = Agent(checkpoint="missing.pt")
        for prompt, answer in [
            ("2.5 公里等于多少米？", "2500 米"), ("1kg等于多少克", "1000 克"),
            ("300毫升换算成升", "0.3 升"), ("1分钟等于多少小时", "1/60 小时"),
            ("5斤换算成公斤", "2.5 公斤"),
        ]:
            with self.subTest(prompt=prompt):
                result = agent.ask(prompt)
                self.assertEqual(result["tool_call"]["tool"], "convert")
                self.assertEqual(result["answer"], answer)
        self.assertEqual(agent.ask("1米换成克")["stop_reason"], "incompatible_units")
        self.assertRegex(agent.ask("现在几点？")["answer"], r"^北京时间 .*\d\d:\d\d:\d\d")
        self.assertRegex(agent.ask("今天星期几？")["answer"], "^星期[一二三四五六日]$")
        self.assertTrue(agent.ask("纽约现在几点？")["answer"].startswith("纽约时间"))
        self.assertIsNone(agent.generate.model)

    def test_ordinary_text_is_not_executed(self):
        agent = Agent(generate=lambda _: {"answer": "ok", "stopped": True, "stop_reason": "end"})
        for text in ["订单重2千克，抄写订单号", "不要回答现在几点", "把“今天几号”翻成英语", "写一篇关于时间的文章"]:
            self.assertEqual(agent.ask(text)["route"], "chat")


class WebTests(unittest.TestCase):
    def test_lan_sources(self):
        address = "192.0.2.10"
        host = address + ":8765"
        for bind in (address, "0.0.0.0"):
            for origin in (None, "http://" + host, "http://" + address + ":3000"):
                self.assertTrue(allowed_source(host, origin, address, bind, 3000))
            for origin in ("http://localhost:3000", "http://192.0.2.11:3000", "http://192.0.2.10:4000"):
                self.assertFalse(allowed_source(host, origin, address, bind, 3000))
            self.assertFalse(allowed_source("example.org:8765", "http://example.org:8765", address, bind, 3000))
        self.assertTrue(allowed_source("gpu-dev3:8765", "http://gpu-dev3:4000", address, "gpu-dev3", 4000))

    @classmethod
    def setUpClass(cls):
        cls.http = make_server(0, "cpu")
        cls.worker = Thread(target=cls.http.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.worker.join()

    def request(self, url, data=None, origin="http://localhost:3000"):
        c = HTTPConnection("127.0.0.1", self.http.server_port, timeout=5)
        try:
            c.request("POST" if data is not None else "GET", url,
                      json.dumps(data) if data is not None else None,
                      {"Content-Type": "application/json", "Origin": origin})
            r = c.getresponse()
            body = r.read()
            return r.status, json.loads(body) if r.getheader("Content-Type").startswith("application/json") else body
        finally:
            c.close()

    def ask(self, prompt, **kwargs):
        data = {"prompt": prompt, "model": "s", "id": uuid4().hex, **kwargs}
        return self.request("/api/agent/chat", data)

    def test_public_files_and_origins(self):
        status, page = self.request("/", origin=f"http://127.0.0.1:{self.http.server_port}")
        self.assertEqual(status, 200)
        self.assertIn(b'id="agent"', page)
        self.assertEqual(self.request("/api/agent")[1]["service"], "atman")
        self.assertEqual(self.request("/api/agent", origin="https://example.org")[0], 403)
        self.assertEqual(self.request("/../outputs/checkpoints/rl_m/best.pt")[0], 404)
        self.assertEqual(self.request("/models/")[0], 404)
        self.assertEqual(self.ask("1+2", max_new_tokens=0)[0], 400)
        self.assertEqual(self.ask("1+2", model="unknown")[0], 400)

    def test_sessions_and_reset(self):
        _, a = self.ask("算总价，每件12元")
        _, b = self.ask("算总价，每件7元")
        self.assertNotEqual(a["session"], b["session"])
        self.assertEqual(self.ask("3件", session=a["session"], model="m")[0], 410)
        self.assertEqual(self.ask("3件", session=a["session"])[1]["answer"], "36 元")
        self.assertEqual(self.ask("3件", session=b["session"])[1]["answer"], "21 元")
        self.request("/api/agent/reset", {"session": a["session"]})
        self.assertEqual(self.ask("1+2", session=a["session"])[0], 410)

    def test_cancel_preserves_pending_question(self):
        state = self.http.state
        started = Event()

        def generate(messages, *, limit, cancel):
            started.set()
            cancel.wait(3)
            return {"answer": "ignored", "stopped": True, "stop_reason": "end"}

        original = state.models["s"]
        try:
            state.models["s"] = generate
            session = self.ask("算总价，每件12元")[1]["session"]
            identifier = uuid4().hex
            responses = []
            thread = Thread(target=lambda: responses.append(self.ask("闲聊", session=session, id=identifier)))
            thread.start()
            self.assertTrue(started.wait(2))
            self.request("/api/agent/cancel", {"id": identifier})
            thread.join(4)
            self.assertEqual(responses[0][0], 409)
            self.assertEqual(self.ask("2件", session=session)[1]["answer"], "24 元")
        finally:
            state.models["s"] = original
