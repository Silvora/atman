"""混合检索、失败重规划、用户偏好与 MCP 逐次审批。"""

from dataclasses import replace
from http.client import HTTPConnection
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from src.agents.agent import Agent, build_registry
from src.agents.knowledge import Passage, PassageIndex
from src.api.server import make_server
from src.harness.mcp import client
from src.harness.memory import Memory
from src.harness.registry import ToolError


def responses(*texts):
    return Mock(side_effect=[dict(answer=text, stopped=True, stop_reason="end", generated_tokens=16) for text in texts])


class MixedPlanning(unittest.TestCase):
    first = '{"tool":"calculator","arguments":{"expression":"7*9"}}'
    goal = '/auto 7组各9人共有几人，再减去3，最后除以4'

    def test_replan_from_last_result(self):
        for response in ['{"finish":true}', 'not json', '{"tool":"calculator","arguments":{"expression":"52+3"}}']:
            model = responses(self.first, response)
            agent = Agent(generate=model)
            paused = agent.ask('/pause ' + self.goal)
            self.assertEqual(paused['status'], 'paused')
            result = agent.ask('/resume')
            self.assertEqual(result['answer'], '15')
            self.assertEqual([s['source'] for s in result['steps']], ['model', 'replan', 'replan'])
            self.assertEqual(result['usage']['recoveries'], 1)
            self.assertEqual(result['usage']['attempts'], 3)
            self.assertEqual(model.call_count, 2)
            self.assertNotIn('除以4', model.call_args_list[0].args[0][-1]['content'])
            self.assertEqual(next(e['preserved'] for e in result['events'] if e['event'] == 'replanned'), 1)

    def test_equivalent_action_and_forbidden_action(self):
        model = responses(self.first, '{"tool":"calculator","arguments":{"expression":"63-3"}}',
                          '{"tool":"calculator","arguments":{"expression":"60/4"}}')
        out = Agent(generate=model).ask(self.goal)
        self.assertEqual(out['answer'], '15')
        self.assertTrue(all(s['source'] == 'model' for s in out['steps']))
        blocked = responses(self.first, '{"tool":"mcp.todo.add_task","arguments":{"title":"写入"}}')
        out = Agent(generate=blocked).ask(self.goal)
        self.assertEqual(out['stop_reason'], 'forbidden')
        self.assertEqual(out['usage']['recoveries'], 0)

    def test_replan_does_not_round_or_change_units(self):
        for action in ['{"tool":"calculator","arguments":{"expression":"1/3"}}',
                       '{"tool":"convert","arguments":{"value":"1","from":"吨","to":"千克"}}']:
            agent = Agent(generate=responses(action))
            reply = agent.ask('/auto 求第一项数值，再把结果从米转换为厘米')
            self.assertEqual(reply['stop_reason'], 'invalid_plan')


class RetrievalTests(unittest.TestCase):
    def test_multi_channel_rerank_and_exact_constraints(self):
        rows = [Passage('a.md#L1', '服务电话注意事项'), Passage('b.md#L9', '南区服务电话是 309。'),
                Passage('c.md#L8', '南区服务电话是 309。'), Passage('d.md#L3', '北区服务电话是 405。')]
        index = PassageIndex(rows)
        result, trace = index.search('“南区”服务电话')
        self.assertEqual(result, [rows[1]])
        self.assertEqual(trace['mode'], 'bm25+tfidf')
        self.assertEqual(trace['hits'][0]['vector_rank'], 1)
        self.assertEqual(trace['hits'][0]['lexical_rank'], 1)
        self.assertEqual(index.find('“南区”服务电话 405'), [])
        self.assertEqual(PassageIndex([]).find('任意资料'), [])

    def test_vector_only_candidate_never_overrides_identifier(self):
        import numpy as np
        encoder = Mock()
        encoder.encode.return_value = np.array([1, 0], dtype=np.float32)
        row = Passage('手册.md#L3', '退货服务请至南门。')
        index = PassageIndex([row], encoder)
        result, trace = index.search('退款')
        self.assertEqual(result, [row])
        self.assertIsNone(trace['hits'][0]['lexical_rank'])
        self.assertEqual(index.find('退款 301'), [])


class PreferenceTests(unittest.TestCase):
    def test_persistence_isolation_and_no_tool_injection(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'memory.db')
            first = Agent(memory=Memory(path, 'alice'))
            first.ask('/prefer 语言=中文')
            first.ask('/prefer 风格=正式')
            first.ask('/prefer 风格=详细')
            first.ask('/remember 我的城市是北京')
            first.ask('/edit 1 我的城市是上海')
            self.assertNotIn('北京', first.ask('/memory')['answer'])
            other = Agent(memory=Memory(path, 'bob'))
            self.assertIn('未找到', other.ask('/edit 1 其他内容')['answer'])
            self.assertNotIn('详细', other.ask('/preferences')['answer'])
            self.assertEqual(first.ask('/prefer 风格=<|system|>')['status'], 'error')
            model = responses('你好', '{"tool":"calculator","arguments":{"expression":"2+3"}}')
            second = Agent('s', memory=Memory(path, 'alice'), generate=model)
            second.ask('我的城市在哪里？')
            messages = model.call_args.args[0]
            self.assertIn('语言=中文；风格=详细', messages[0]['content'])
            self.assertNotIn('上海', messages[0]['content'])
            self.assertIn('上海', messages[-1]['context'])
            second.ask('/auto 2+3')
            self.assertNotIn('风格=详细', str(model.call_args))
            self.assertNotIn('上海', str(model.call_args))
            second.ask('/unprefer 风格')
            self.assertEqual(first.ask('/preferences')['answer'], '语言=中文')


class ApprovalTests(unittest.TestCase):
    service = client.Service('todo', (sys.executable, '-B', '-m', 'src.harness.mcp.todo'), ('list_tasks',),
                             approval_tools=('add_task', 'complete_task'))
    command = '/mcp todo.add_task {"title":"核对资料"}'

    def setUp(self):
        self.registry = build_registry((self.service,))
        self.agent = Agent(registry=self.registry, generate=Mock(side_effect=AssertionError))

    @patch.object(client, 'invoke', return_value='ok')
    def test_preview_is_not_a_capability_and_ticket_is_single_use(self, invoke):
        request = self.agent.ask(self.command)
        self.assertEqual(request['status'], 'confirmation')
        request['approval']['arguments']['title'] = '被篡改的内容'
        token = request['approval']['id']
        other = Agent(registry=self.registry)
        self.assertEqual(other.ask('/approve ' + token)['stop_reason'], 'approval_invalid')
        with self.assertRaises(ToolError):
            self.registry.execute('mcp.todo.add_task', {'title': '越权'})
        invoke.assert_not_called()
        reply = self.agent.ask('/approve ' + token)
        self.assertEqual(reply['stop_reason'], 'approved')
        self.assertEqual(invoke.call_args.args[2], {'title': '核对资料'})
        self.assertEqual(self.agent.ask('/approve ' + token)['stop_reason'], 'approval_invalid')
        invoke.assert_called_once()
        self.assertFalse(self.agent.history)

    @patch.object(client, 'invoke', side_effect=ToolError('timeout', '超时'))
    def test_timeout_never_retries_or_restores_ticket(self, invoke):
        token = self.agent.ask(self.command)['approval']['id']
        self.assertEqual(self.agent.ask('/approve ' + token)['stop_reason'], 'outcome_unknown')
        self.assertEqual(self.agent.ask('/approve ' + token)['stop_reason'], 'approval_invalid')
        invoke.assert_called_once()

    def test_lan_without_token_still_requires_write_confirmation(self):
        # 仅构造监听器，在进程内提交请求；不在测试时向内网提供服务。
        with make_server(0, host='0.0.0.0', servers=(self.service,)) as web:
            self.assertIsNone(web.api_token)
            status, reply = web.state.chat({'model': 's', 'prompt': self.command, 'id': uuid4().hex})
            self.assertEqual(status, 200)
            self.assertEqual(reply['status'], 'confirmation')
            self.assertEqual(reply['approval']['tool'], 'mcp.todo.add_task')

    @unittest.skipUnless(find_spec('mcp'), '需要可选 MCP 依赖')
    def test_web_session_calls_real_stdio_after_approval(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'todo.db')
            service = replace(self.service, command=(*self.service.command, str(path)))
            web = make_server(0, 'cpu', servers=(service,))
            worker = Thread(target=web.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
            worker.start()
            self.addCleanup(web.server_close)
            self.addCleanup(worker.join)
            self.addCleanup(web.shutdown)

            def ask(prompt, session=None):
                body = json.dumps({'model': 's', 'prompt': prompt, 'id': uuid4().hex, 'session': session})
                connection = HTTPConnection('127.0.0.1', web.server_port, timeout=20)
                try:
                    connection.request('POST', '/api/agent/chat', body, {'Content-Type': 'application/json'})
                    reply = connection.getresponse()
                    self.assertEqual(reply.status, 200)
                    return json.load(reply)
                finally:
                    connection.close()

            request = ask(self.command)
            session = request['session']
            confirm = '/approve ' + request['approval']['id']
            self.assertEqual(ask(confirm)['stop_reason'], 'approval_invalid')
            self.assertFalse(path.exists())
            self.assertEqual(ask(confirm, session)['stop_reason'], 'approved')
            self.assertEqual(ask(confirm, session)['stop_reason'], 'approval_invalid')
            self.assertIn('待处理', ask('/mcp todo.list_tasks', session)['answer'])
            requested = ask('/mcp todo.complete_task {"task_id":1}', session)
            self.assertEqual(ask('/approve ' + requested['approval']['id'], session)['stop_reason'], 'approved')
            self.assertIn('已完成', ask('/mcp todo.list_tasks', session)['answer'])

    @patch.object(client, 'invoke', side_effect=AssertionError)
    def test_denial_expiry_reset_and_cancellation(self, invoke):
        for action in ('deny', 'reset', 'another', 'expiry', 'cancel'):
            token = self.agent.ask(self.command)['approval']['id']
            if action == 'reset':
                self.agent.reset()
            elif action == 'another':
                self.agent.ask('1+2')
            elif action == 'deny':
                self.assertEqual(self.agent.ask('/deny ' + token)['stop_reason'], 'denied')
            elif action == 'expiry':
                self.agent.approval = replace(self.agent.approval, expires=0)
            else:
                event = Event()
                event.set()
                self.assertEqual(self.agent.ask('/approve ' + token, cancel=event)['stop_reason'], 'cancelled')
            self.assertEqual(self.agent.ask('/approve ' + token)['stop_reason'], 'approval_invalid')
        invoke.assert_not_called()
