"""网页接口测试只启动临时回环端口，无需权重或 GPU。"""

from http.client import HTTPConnection
from io import StringIO
import json
import os
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from src.agents.runtime import Agent
from src.agents.server import allowed_source, make_server
from src.api import server as web


class WebLaunchTests(unittest.TestCase):
    def test_lan_default_does_not_require_a_token_or_a_terminal(self):
        with (patch.dict(os.environ, {}, clear=True), patch('sys.argv', ['agent_web']),
              patch('sys.stderr') as terminal, patch('sys.stdout', new_callable=StringIO) as out,
              patch.object(web, 'make_server') as start):
            for interactive in (True, False):
                terminal.isatty.return_value = interactive
                web.main()
                self.assertEqual(start.call_args.args[0], 8765)
                self.assertEqual(start.call_args.args[3], '0.0.0.0')
                self.assertIsNone(start.call_args.kwargs['api_token'])
            self.assertIn('内网免令牌', out.getvalue())
            terminal.write.assert_not_called()

    def test_configured_token_is_validated_and_never_printed(self):
        with (patch.dict(os.environ, {}, clear=True), patch('sys.argv', ['agent_web']),
              patch('sys.stderr', new_callable=StringIO) as err, patch('sys.stdout', new_callable=StringIO) as out,
              patch.object(web, 'make_server') as start):
            os.environ['ATMAN_API_TOKEN'] = 'short'
            with self.assertRaises(SystemExit):
                web.main()
            self.assertIn('ATMAN_API_TOKEN', err.getvalue())
            start.assert_not_called()
            token = os.environ['ATMAN_API_TOKEN'] = uuid4().hex
            web.main()
            self.assertEqual(start.call_args.kwargs['api_token'], token)
            self.assertNotIn(token, out.getvalue() + err.getvalue())
            self.assertNotIn('内网免令牌', out.getvalue())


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
    def test_tokenless_access_checks_direct_peer_not_forwarded_headers(self):
        request = Mock()
        request.server.api_token = None
        request.server.bind_host = '0.0.0.0'
        request.server.web_port = 3000
        request.connection.getsockname.return_value = ('192.168.1.2', 8765)
        request.headers = {'Host': '192.168.1.2:8765', 'X-Forwarded-For': '127.0.0.1'}
        for peer in ('127.0.0.1', '10.0.1.2', '172.16.0.1', '172.31.255.1', '192.168.1.10'):
            request.client_address = (peer, 1234)
            self.assertTrue(web.Handler.allowed(request), peer)
        for peer in ('172.15.255.1', '172.32.0.1', '192.0.2.1', '8.8.8.8', '169.254.1.2'):
            request.client_address = (peer, 1234)
            self.assertFalse(web.Handler.allowed(request), peer)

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

    def test_distilled_chat_and_rl_are_independent(self):
        state = self.http.state
        self.assertFalse(state.tool_models)  # 普通蒸馏对话不依赖 --distilled-tools。
        for size in ('s', 'm'):
            key = 'distill-' + size
            self.assertIn(key, self.request('/api/agent')[1]['models'])
            self.assertIn(key, self.request('/api/health')[1]['files_ready'])
            def generator(answer):
                return Mock(return_value={'answer': answer, 'stopped': True, 'stop_reason': 'end'})
            rl, student = generator('RL'), generator('蒸馏')
            with patch.dict(state.models, {key: student, size: rl}):
                status, reply = self.ask('打个招呼', model=key)
                self.assertEqual((status, reply['answer']), (200, '蒸馏'))
                self.assertEqual(self.ask('继续', model=size, session=reply['session'])[0], 410)
                self.assertEqual(self.ask('继续', model=key, session=reply['session'])[1]['answer'], '蒸馏')
                self.assertEqual(self.ask('打个招呼', model=size)[1]['answer'], 'RL')
                self.assertEqual((student.call_count, rl.call_count), (2, 1))
        self.assertEqual(self.ask('打个招呼', model='distill-l')[0], 400)
        self.assertEqual(self.ask('打个招呼', model=['s'])[0], 400)

    def test_distilled_chat_reuses_tool_weights(self):
        state = web.Sessions('cpu', distilled_tools=True)
        for size in ('s', 'm'):
            model = state.models['distill-' + size]
            self.assertIs(model, state.tool_models[size])
            self.assertIsNot(model, state.models[size])
            self.assertEqual(model.stage, 'distill')
            self.assertIsNone(model.model)

    def test_distilled_chat_is_selectable_without_tool_override(self):
        _, info = self.request('/api/agent')
        self.assertFalse(info['distilled_tools'])
        self.assertEqual(set(info['models']), {'s', 'm', 'distill-s', 'distill-m'})
        for size in ('s', 'm'):
            student = 'distill-' + size
            self.assertEqual(self.http.state.models[student].stage, 'distill')
            self.assertEqual(self.http.state.models[student].size, size)
            reply = {'stopped': True, 'stop_reason': 'end'}
            with patch.dict(self.http.state.models, {
                size: Mock(return_value={**reply, 'answer': 'RL'}),
                student: Mock(return_value={**reply, 'answer': '蒸馏'}),
            }):
                status, first = self.ask('你好', model=student)
                self.assertEqual((status, first['answer']), (200, '蒸馏'))
                self.assertEqual(self.ask('继续', model=size, session=first['session'])[0], 410)
                self.assertEqual(self.ask('继续', model=student, session=first['session'])[1]['answer'], '蒸馏')
                self.assertEqual(self.ask('你好', model=size)[1]['answer'], 'RL')
        for invalid in ('distill-x', '../distill-s', ['s']):
            self.assertEqual(self.ask('你好', model=invalid)[0], 400)

    def test_distilled_chat_and_tool_planner_share_weights(self):
        state = web.Sessions(device='cpu', distilled_tools=True)
        for size in ('s', 'm'):
            self.assertIs(state.models['distill-' + size], state.tool_models[size])
            self.assertIsNot(state.models[size], state.tool_models[size])
            self.assertIsNone(state.tool_models[size].model)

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
