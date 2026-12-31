"""无需教师、GPU 或训练资料的工具语料回归检查。"""

from copy import deepcopy
import json
import unittest

from src.agents.prompts import LOCAL_SCHEMAS, tool_prompt
from src.distillation.catalog import decisions, loads, parameters, schema, time_clause, unpack
from src.distillation.corrections import correction
from src.distillation.coverage import conversion_chain
from src.distillation.toolace import identifier, parse_single
from src.distillation.xlam import eligible, grounded, normalize, translated
from src.distillation.dynamic import localize, verify_interfaces
from src.distillation.sources import arithmetic
from src.distillation.teacher import make_row, replay
from src.benchmarks.unseen import summarize


class DynamicTests(unittest.TestCase):
    def setUp(self):
        self.fn = {'name': 'get_price', 'description': '查询价格', 'parameters': {'properties': {
            'name': {'type': 'string', 'description': '物品名'}, 'count': {'type': 'integer'}},
            'required': ['name']}}

    def test_parameters(self):
        self.assertIn('count?', schema(self.fn)[1])
        self.assertEqual(parameters(self.fn, {'name': '梨', 'count': 2}), {'name': '梨', 'count': '2'})
        for bad in ({}, {'name': '梨', 'count': True}, {'name': '梨', 'other': '1'}):
            with self.assertRaises(ValueError):
                parameters(self.fn, bad)
        with self.assertRaises(ValueError):
            schema(dict(self.fn, name='execute_command'))
        with self.assertRaises(ValueError):
            loads('{"a": 1, "a": 2}')

    def test_external_calls_are_data_not_expressions(self):
        self.assertEqual(parse_single('[Get Price(item="梨", count=2)]'), ('Get Price', {'item': '梨', 'count': 2}))
        self.assertEqual(identifier('Get LocalPrice'), 'get_local_price')
        for bad in ('[Get Price(item=foo())]', '[Get Price(**d)]', '[Get Price(x=3,x=4)]',
                    '[Get Price(a=1), Get Price(a=2)]', '[Get Price(a=1+2)]'):
            with self.assertRaises((SyntaxError, ValueError)):
                parse_single(bad)

    def test_xlam_grounding_and_exclusions(self):
        fn = normalize(dict(name='get_price', description='查询价格', parameters={
            'name': {'type': 'str', 'default': '默认'}, 'count': {'type': 'int, optional'}}))
        self.assertEqual(fn['parameters']['required'], ['name'])
        msgs = decisions('查 15 个 Kiwi 的价格', [fn], [('get_price', {'name': 'Kiwi', 'count': 15}, '')])[0][1]
        self.assertIsNotNone(translated(msgs, 'Kiwi 买 15 个要多少钱？'))
        self.assertIsNone(translated(msgs, 'Kiwi 买 155 个要多少钱？'))
        self.assertIsNone(translated(msgs, '买 15 个梨要多少钱？'))
        self.assertFalse(grounded('115 个 Kiwi', loads(msgs[-1]['content'])))
        self.assertFalse(eligible(msgs, {'get_price'}))
        self.assertTrue(eligible(msgs, set()))

    def test_grounded_cross_tool_chain(self):
        q = '一袋洗衣粉重800克，5袋这样的洗衣粉一共重多少千克．'
        actions, answer = conversion_chain(q, 'x=800*5/1000', '4')
        self.assertEqual(answer, '4 千克')
        self.assertEqual(actions[0]['arguments'], {'expression': '800*5'})
        self.assertEqual(actions[1]['arguments'], {'value': '4000', 'from': '克', 'to': '千克'})
        self.assertIsNone(conversion_chain(q, 'x=800*5/100', '40'))
        self.assertIsNone(conversion_chain(q, 'x=800*6/1000', '4.8'))
        self.assertIsNone(conversion_chain(q, 'x=800*5/1000', '5'))

    def test_future_observations_never_in_prompt(self):
        calls = [('get_price', {'name': '梨'}, 'PRICE_FIRST'), ('get_price', {'name': '苹果'}, 'PRICE_LAST')]
        trace = decisions('请问梨和苹果的价格？', [self.fn], calls)
        self.assertEqual([k for k, _ in trace], ['schema_multi', 'schema_multi', 'schema_finish'])
        self.assertNotIn('PRICE_FIRST', str(trace[0]))
        self.assertIn('PRICE_FIRST', str(trace[1]))
        self.assertNotIn('PRICE_LAST', str(trace[1]))
        self.assertIn('PRICE_LAST', str(trace[2]))
        self.assertEqual(loads(trace[2][1][-1]['content']), {'finish': True})
        with self.assertRaises(ValueError):
            decisions('请问梨的价格？', [self.fn], [('get_price', {'name': '梨', 'count': 41}, 'ok')])
        with self.assertRaises(ValueError):
            unpack([{}, {}, {'role': 'assistant', 'tool_calls': [{}, {}]}, {'role': 'tool', 'content': '{}'}, {}])

    def test_matching_clock_only(self):
        turns = [{'tool_calls': [{'function': {'name': 'get_current_time', 'arguments': {'timezone': 'Europe/London'}}}]}]
        self.assertEqual(time_clause('伦敦现在几点？然后查询天气', turns)[1], {'zone': '伦敦', 'kind': 'time'})
        self.assertIsNone(time_clause('东京现在几点？然后查询天气', turns))

    def test_correction_and_runtime_prompt_agree(self):
        goal, actions, expected = arithmetic('6+8', '6+8', '14')
        task = dict(goal=goal, actions=actions, expected=expected, source_ref='math:1', group='A', fail_once=False)
        history, target = replay(task)[0]
        row = make_row(task, 1, history, target, json.dumps(target))
        original = deepcopy(row)
        fixed, answer = correction(row)
        self.assertEqual(row, original)
        self.assertEqual(answer, target)
        self.assertEqual(loads(fixed[1]['content'])['错误'], 'invalid_arguments')
        self.assertEqual(fixed[0], localize(history)[0])
        self.assertEqual(fixed[0]['content'], tool_prompt(LOCAL_SCHEMAS))

    def test_unseen_keeps_arguments_separate(self):
        summary = summarize([dict(target={'tool': 'weather'}, valid=True, tool_correct=True, exact=False)])
        self.assertEqual(summary['tool_correct']['passed'], 1)
        self.assertEqual(summary['exact']['passed'], 0)

    def test_exclude_unseen_names_even_as_distractors(self):
        query = '请帮我查询梨的价格'
        msgs = decisions(query, [self.fn], [('get_price', {'name': '梨'}, '3')])[0][1]
        row = dict(origin='minimind_tools', kind='schema_single', messages=msgs, source_ref='example:1')
        other = dict(self.fn, name='query_cost')
        unseen = decisions('请问桃子卖多少钱', [other], [('query_cost', {'name': '桃子'}, '5')])[0][1]
        verify_interfaces({'train': [row]}, [{'messages': unseen}])
        state = loads(msgs[1]['content'])
        state['可用工具'].append('query_cost')
        msgs[1]['content'] = json.dumps(state)
        with self.assertRaisesRegex(ValueError, '未见工具'):
            verify_interfaces({'train': [row]}, [{'messages': unseen}])
