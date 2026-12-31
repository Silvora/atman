"""混合蒸馏、双权重路由、增量解码及服务边界的无权重回归测试。"""

from copy import deepcopy
from http.client import HTTPConnection
import json
from threading import Thread
import unittest
from unittest.mock import Mock

import torch

from src.agents.agent import Agent
from src.api.server import make_server
from src.distillation.mixed import audit, valid_turns
from src.distillation.reference import reference
from src.harness.inference import Inference
from src.model import AtmanLM, ModelConfig


def example(user, origin='teacher'):
    return {'messages': [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': '结果'}],
            'group': user, 'source_ref': user, 'origin': origin}


class MixedTests(unittest.TestCase):
    def test_overlap_and_role_validation(self):
        parts = {'train': [example('甲')], 'validation': [example('乙')],
                 'retention': [example('丙', 'sft_replay')]}
        audit(parts)
        for name in ('group', 'source_ref', 'messages'):
            changed = deepcopy(parts)
            changed['train'][0][name] = parts['retention'][0][name]
            with self.assertRaises(ValueError):
                audit(changed)
        self.assertFalse(valid_turns(example('非法<|assistant|>')['messages']))
        self.assertFalse(valid_turns(example('丙')['messages'][::-1]))
        self.assertTrue(valid_turns(example('甲')['messages'] + example('甲的追问')['messages']))

    def test_reference_checks_result_and_operand_grounding(self):
        row = {'question_chinese': '水果店运进2吨水果和3000千克水果，一共运进多少千克水果？',
               'equation': 'x=2*1000+3000', 'result': '5000'}
        _, actions, gold = reference(row)
        self.assertEqual(gold, '5000')
        self.assertEqual([a['tool'] for a in actions], ['convert', 'calculator'])
        self.assertEqual(actions[1]['arguments']['expression'], '2000+3000')
        self.assertIsNone(reference(dict(row, result='6000')))
        self.assertIsNone(reference(dict(row, equation='x=2*500+3000', result='4000')))
        self.assertIsNone(reference(dict(row, equation='x=4900+100')))


class ReleaseTests(unittest.TestCase):
    def test_kv_cache_matches_full_causal_prefix(self):
        torch.manual_seed(12)
        model = AtmanLM(ModelConfig(num_layers=2, hidden_size=16, intermediate_size=32,
                                    num_heads=2, max_seq_len=7)).eval()
        tokens = torch.tensor([[3, 20, 52, 4, 91, 81, 77]])
        cache = [[], []]
        for n in range(3, 8):
            prefix = tokens[:, :n]
            actual = model.decode(prefix if n == 3 else prefix[:, -1:], cache)
            torch.testing.assert_close(actual, model(prefix)[:, -1], rtol=1e-5, atol=1e-6)
        with self.assertRaises(ValueError):
            model.decode(tokens[:, -1:], cache)
        torch.testing.assert_close(model.decode(tokens[:, :2], [[], []]), model(tokens[:, :2])[:, -1])
        with self.assertRaises(ValueError):
            Inference('s', device='cuda', int8=True)

    def test_tool_model_isolated_and_resumable(self):
        chat = Mock(return_value={'answer': '你好', 'stop_reason': 'end', 'stopped': True})
        tool = Mock(side_effect=[{'answer': json.dumps(a), 'generated_tokens': 12, 'stopped': True} for a in
                                 [{'tool': 'calculator', 'arguments': {'expression': '6*7'}}, {'finish': True}]])
        a = Agent(generate=chat, tool_generate=tool)
        self.assertEqual(a.ask('打个招呼')['answer'], '你好')
        self.assertEqual(a.ask('/pause /auto 六个七是多少')['status'], 'paused')
        self.assertEqual(a.ask('/resume')['answer'], '42')
        self.assertEqual(a.ask('36+6')['answer'], '42')
        self.assertEqual((chat.call_count, tool.call_count), (1, 2))

    def test_units_and_permissions(self):
        a = Agent(generate=Mock(side_effect=AssertionError))
        self.assertEqual(a.ask('/team 2吨换成千克 | 上一步+150')['answer'], '1. 2000 千克\n2. 2150')
        self.assertEqual(a.ask('/plan 3/2 | 上一步公里换算成米 | 上一步米换算成厘米')['answer'], '150000 厘米')
        for goal in ('1千米换成米 | 上一步吨换成克', '1+2 | /read 上一步', '2+1 | 上一步9+3'):
            self.assertEqual(a.ask('/plan ' + goal)['stop_reason'], 'invalid_plan')

    def test_api_auth_applies_to_health_and_post(self):
        with self.assertRaises(ValueError):
            make_server(0, api_token='short')
        token = 'x' * 32
        with make_server(0, 'cpu', distilled_tools=True, api_token=token) as server:
            worker = Thread(target=server.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
            worker.start()
            try:
                for path, method, key, expected in [('/api/health', 'GET', '', 401),
                                                    ('/api/agent/chat', 'POST', 'wrong', 401),
                                                    ('/api/agent', 'GET', token, 200)]:
                    c = HTTPConnection('127.0.0.1', server.server_port, timeout=4)
                    try:
                        c.request(method, path, headers={'Authorization': 'Bearer ' + key})
                        response = c.getresponse()
                        self.assertEqual(response.status, expected)
                        data = json.loads(response.read())
                        self.assertNotIn(token, str(data))
                        if expected == 200:
                            self.assertTrue(data['distilled_tools'])
                    finally:
                        c.close()
            finally:
                server.shutdown()
                worker.join()
