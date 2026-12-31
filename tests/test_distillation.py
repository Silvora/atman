"""离线单测只用固定小样例，不下载模型或改动真实语料。"""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from tokenizers import Tokenizer, models, pre_tokenizers

from src.alignment.data import load_sft_tokenizer
from src.distillation.train import encode_split, queue, train
from src.distillation.verify import check, check_trace
from src.distillation.sources import (Exclusions, arithmetic, call, clean, compact, conversion,
                                      group_key, groups_for, signature, template)
from src.distillation.teacher import accepts, generate, infer, make_row, replay, teacher_prompt
from src.model import AtmanLM, ModelConfig
from src.pretraining.data import SPECIAL_TOKENS, sha256_file
from src.reasoning.data import group_split
from src.utils.training_config import DISTILL_CONFIG, load_config

ROOT = Path(__file__).resolve().parents[1]


def task(item, *, fail_once=False):
    goal, actions, expected = item
    return dict(goal=goal, actions=actions, expected=expected, source_ref='sample:1', group=group_key(goal, actions),
                split='train', fail_once=fail_once)


def units(q, a):
    return conversion({'question': f"b'{q}\\n'", 'answer': f"b'{a}\\n'"})


class DistillationTests(unittest.TestCase):
    def test_conversion_preserves_quantities_and_checks_original_answer(self):
        good = units('What is 1.25 litres in millilitres?', '1250')
        self.assertEqual(good[2], '1250 毫升')
        self.assertEqual(len(replay(task(good))), 1)  # 明确单步任务由运行时直接完成
        self.assertIsNone(units('What is 1.25 litres in millilitres?', '125'))
        self.assertIsNone(units('Convert 17 miles to kilometres.', '27.36'))
        self.assertIsNone(units('How many minutes are there in 1/3 of an hour?', '20'))
        self.assertIsNone(arithmetic('9-3', '9-3', '7'))

    def test_replay_uses_live_states_and_never_exposes_gold(self):
        case = task(units('How many minutes are there in 5/4 of an hour?', '75'), fail_once=True)
        trace = replay(case)
        states = [json.loads(h[1]['content']) for h, _ in trace]
        self.assertEqual([a.get('tool') for _, a in trace], ['calculator', 'calculator', 'convert', None])
        self.assertEqual(states[0]['已完成'], [])
        self.assertEqual(states[1]['错误'], 'tool_failed')
        self.assertEqual(states[2]['已完成'][0]['result'], '5/4')
        self.assertEqual(states[3]['已完成'][-1]['result'], '75 分钟')
        self.assertEqual(trace[-1][1], {'finish': True})
        request = teacher_prompt(trace[0][0])
        self.assertNotIn(case['expected'], compact(request))
        self.assertNotIn(case['source_ref'], compact(request))
        self.assertEqual(request[1], trace[0][0][1])
        self.assertNotEqual(request[0], trace[0][0][0])
        with self.assertRaises(ValueError):
            replay(dict(case, expected='错误答案'))

    def test_answer_equivalence_is_not_action_equivalence(self):
        target = call('calculator', expression='16+5')
        self.assertTrue(accepts(compact(call('calculator', expression='5 + 16')), target))
        for text in [None, '{"finish":true}', '{"tool":"calculator","tool":"calculator","arguments":{}}',
                     compact(call('calculator', expression='21+0')), '```json\n{}\n```']:
            self.assertFalse(accepts(text, target))

    def test_decomposition_does_not_change_student_state_or_supply_the_answer(self):
        case = task(units('How many minutes are there in 5/4 of an hour?', '75'))
        trace = replay(case)
        history = trace[1][0]
        before = deepcopy(history)
        request = teacher_prompt(history, decompose=True)
        self.assertEqual(history, before)
        self.assertIn('"result":"5/4"', history[-1]['content'])
        self.assertIn('"result":"1.25"', request[-1]['content'])
        self.assertNotIn(case['expected'], compact(request))
        self.assertNotIn('"result"', teacher_prompt(trace[0][0], decompose=True)[1]['content'])

    def test_bad_final_step_discards_the_entire_trajectory(self):
        case = task(arithmetic('先算出六加五，再乘二。', '(6+5)*2', '22', split=True))
        trace = replay(case)
        self.assertEqual(trace[1][1]['arguments']['expression'], '11*2')
        replies = iter([compact(target) for _, target in trace[:-1]] + [None])
        with patch('src.distillation.teacher.load_sft_tokenizer', return_value=(None, None)), \
                patch('src.distillation.teacher.fits', return_value=True):
            splits, stats = generate([case], lambda histories: [next(replies)], 1)
        self.assertEqual(splits, {'train': [], 'validation': []})
        self.assertEqual(stats['truncated'], 1)

    @patch('src.distillation.verify.fits', return_value=True)
    def test_check_redetects_modified_model_inputs(self, _):
        case = task(arithmetic('17+2', '17+2', '19'))
        history, target = replay(case)[0]
        row = make_row(case, 1, history, target, compact(target))
        check_trace(case, [row], None, None)
        changed = deepcopy(row)
        changed['messages'][1]['content'] += '答案：19'
        with self.assertRaises(ValueError):
            check_trace(case, [changed], None, None)

    def test_holdout_blocks_templates_actions_and_prior_references(self):
        guard = Exclusions.__new__(Exclusions)
        guard.refs = {'old:7'}
        guard.prompts = {clean('请问价格？')}
        guard.patterns = {template('请算 44 + 52')}
        guard.actions = {signature(call('calculator', expression='9*17'))}
        self.assertTrue(guard.blocked('问别的事', [], 'old:7'))
        self.assertTrue(guard.blocked('请问价格?', [], 'new:7'))
        self.assertTrue(guard.blocked('请算 2+35', [], 'new:7'))
        self.assertTrue(guard.blocked('换种问法', [call('calculator', expression='17×9')], 'new:7'))
        self.assertFalse(guard.blocked('其它', [call('calculator', expression='17×8')], 'new:7'))
        a = task(units('Convert 1.2 litres to millilitres.', '1200'))
        b = task(units('Convert 1200 millilitres to litres.', '1.2'))
        self.assertEqual(a['group'], b['group'])

    def test_cli_rejects_invalid_modes_before_background_launch(self):
        script = ROOT / 'scripts/distill.sh'
        for args in [('train', 'm'), ('check', '0'), ('prepare', '0,1'), ('m', '0,0'),
                     ('both', ''), ('dry-run',), ('dry-run', 's', '0,'), ('m', '0', '1')]:
            self.assertEqual(subprocess.run(['bash', script, *args], capture_output=True).returncode, 2)

    def test_links_via_template_and_equivalent_action_are_transitive(self):
        rows = [dict(task(arithmetic(q, e, answer)), source_ref=str(i))
                for i, (q, e, answer) in enumerate([('3箱每箱7件共几件', '3*7', 21),
                                                    ('5箱每箱8件共几件', '5*8', 40),
                                                    ('8*5', '8*5', 40)])]
        keys = groups_for(rows)
        self.assertEqual(len(set(keys.values())), 1)
        self.assertEqual(keys, groups_for(list(reversed(rows))))

    def test_parquet_round_trip_and_checksum_failure(self):
        choices = {}
        for i in range(1, 100):
            case = task(arithmetic(f'{i}+2', f'{i}+2', i+2))
            name = group_split(case['group'])
            choices[name] = dict(case, source_ref=f'sample:{i}', split=name)
            if len(choices) == 2:
                break
        self.assertEqual(set(choices), {'train', 'validation'})

        def fixture(histories):
            return [compact(call('calculator', expression=json.loads(h[1]['content'])['目标'])) for h in histories]

        with TemporaryDirectory() as temp, patch('src.distillation.teacher.Teacher', return_value=fixture), \
                patch('src.distillation.verify.Exclusions') as exclusions, \
                patch('src.distillation.teacher.load_sft_tokenizer', return_value=(None, None)), \
                patch('src.distillation.verify.load_sft_tokenizer', return_value=(None, None)), \
                patch('src.distillation.teacher.fits', return_value=True), \
                patch('src.distillation.verify.fits', return_value=True):
            folder = Path(temp)
            stub = {'meta': {'exclusions': {}}, 'tasks': list(choices.values())}
            (folder / 'candidates.json').write_text(compact(stub), encoding='utf-8')
            exclusions.return_value.files = {}
            exclusions.return_value.blocked.return_value = False
            with patch('src.distillation.teacher.TOKENIZER', Path(__file__)), \
                    patch('src.distillation.verify.TOKENIZER', Path(__file__)):
                infer(folder, 'cpu', 2)
                check(folder)
                (folder / 'train.parquet').write_bytes(b'bad file')
                with self.assertRaisesRegex(ValueError, '校验失败'):
                    check(folder)


def distributed_student(rank, init, config, data):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=init, rank=rank, world_size=2)
    try:
        train(config, data, torch.device('cpu'), rank, 2)
    finally:
        dist.destroy_process_group()


class StudentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'distill_s'
        self.parent = self.root / 'rl_s' / 'best.pt'
        self.parent.parent.mkdir()
        self.config = load_config(ROOT / DISTILL_CONFIG, 's')
        self.config.update(parent_checkpoint=str(self.parent), output_dir=str(self.output),
                           global_batch_size=2, batch_size=1, epochs=1)
        spec = ModelConfig(num_layers=1, hidden_size=16, intermediate_size=32, num_heads=2, max_seq_len=16)
        torch.save({'stage': 'rl', 'step': 42, 'model_config': asdict(spec),
                    'model': AtmanLM(spec).state_dict(), 'tokenizer_sha256': 'fixture'}, self.parent)
        # 训练尾批仅一项，双进程时第二个 rank 应贡献零梯度且不阻塞。
        rows = [(torch.tensor([1, i, 2]), torch.tensor([-100, 2, i])) for i in range(3, 7)]
        self.data = ({'train': rows[:3], 'validation': rows[3:]}, {'tokenizer_sha256': 'fixture'}, spec.vocab_size)

    def test_only_canonical_action_and_stop_receive_labels(self):
        words = [*SPECIAL_TOKENS, 'rule', 'goal', '{"finish":true}', 'audit']
        vocab = {word: n for n, word in enumerate(words)}
        tok = Tokenizer(models.WordLevel(vocab, unk_token='<|unk|>'))
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok.add_special_tokens(SPECIAL_TOKENS)
        tok.save(str(self.root / 'tokenizer.json'))
        tokenizer, ids = load_sft_tokenizer(self.root / 'tokenizer.json')
        path = self.root / 'train.parquet'
        messages = [{'role': 'system', 'content': 'rule'}, {'role': 'user', 'content': 'goal'},
                    {'role': 'assistant', 'content': '{"finish":true}'}]
        pq.write_table(pa.table({'messages': [messages], 'teacher_reply': ['audit'], 'source_ref': ['audit']}), path)
        summary = {'rows': 1, 'sha256': sha256_file(path)}
        [(x, y)] = encode_split(path, summary, tokenizer, ids)
        self.assertNotIn(vocab['audit'], x.tolist())
        self.assertEqual(x[-2].item(), ids['<|assistant|>'])
        self.assertEqual(y[y != -100].tolist(), [vocab['{"finish":true}'], ids['<|end|>']])
        with self.assertRaisesRegex(ValueError, '不一致'):
            encode_split(path, dict(summary, sha256='changed'), tokenizer, ids)

    def test_queue_checks_parents_and_protects_other_stages(self):
        path = self.root / 'distill.json'
        configs = {s: dict(self.config, model_size=s, output_dir=str(self.root / f'distill_{s}')) for s in 'sm'}
        path.write_text(json.dumps(configs))
        self.assertEqual([c['model_size'] for c in queue(path, 'both')], ['s', 'm'])
        configs['m']['output_dir'] = str(self.root / 'rl_s')
        path.write_text(json.dumps(configs))
        with self.assertRaises(ValueError):
            queue(path, 'both')

    def test_mixed_checkpoint_uses_both_validation_streams(self):
        splits, identity, size = self.data
        splits['retention'] = splits['train'][:2]
        train(self.config, (splits, identity, size), torch.device('cpu'))
        best = torch.load(self.output / 'best.pt', map_location='cpu', weights_only=True)
        self.assertAlmostEqual(best['best_validation_loss'], (best['tool_loss'] + best['retention_loss']) / 2)
        self.assertEqual(best['retention_tokens'], 4)

    def test_dry_run_and_wrong_checkpoint_never_write(self):
        cpu = torch.device('cpu')
        train(self.config, self.data, cpu, dry_run=True)
        with self.assertRaisesRegex(ValueError, '模型规格'):
            train(dict(self.config, model_size='m'), self.data, cpu)
        with self.assertRaisesRegex(ValueError, '分词器'):
            train(self.config, (self.data[0], {'tokenizer_sha256': 'bad'}, 8192), cpu)
        torch.save({'stage': 'sft'}, self.parent)
        with self.assertRaisesRegex(ValueError, 'RL'):
            train(self.config, self.data, cpu)
        self.assertFalse(self.output.exists())

    def test_fresh_training_and_last_partial_batch(self):
        fingerprint = sha256_file(self.parent)
        for _ in range(2):
            train(self.config, self.data, torch.device('cpu'))
            latest = torch.load(self.output / 'latest.pt', weights_only=True)
            best = torch.load(self.output / 'best.pt', weights_only=True)
            self.assertEqual((latest['stage'], latest['step'], latest['total_steps']), ('distill', 2, 2))
            self.assertEqual(next(iter(latest['optimizer']['state'].values()))['step'].item(), 2)
            self.assertEqual(best['step'], latest['best_step'])
            self.assertEqual(best['parent_step'], 42)
            self.assertEqual(best['parent_sha256'], fingerprint)
            self.assertNotIn('optimizer', best)
        self.assertEqual(sha256_file(self.parent), fingerprint)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), '需要 Gloo')
    def test_two_ranks_match_single_process(self):
        train(self.config, self.data, torch.device('cpu'))
        single = torch.load(self.output / 'latest.pt', weights_only=True)
        init = (self.root / 'rendezvous').as_uri()
        torch.multiprocessing.spawn(distributed_student, args=(init, self.config, self.data), nprocs=2)
        multi = torch.load(self.output / 'latest.pt', weights_only=True)
        self.assertEqual(multi['validation_tokens'], single['validation_tokens'])
        torch.testing.assert_close(multi['model'], single['model'], rtol=1e-5, atol=1e-6)
