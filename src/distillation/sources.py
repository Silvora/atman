"""将公开训练题映射到本地工具。原始答案只做离线核验，不拼入模型输入。"""

import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import json
import re
import unicodedata

import pyarrow.parquet as pq

from ..agents.router import route
from ..alignment.data import ROOT
from ..alignment.sources.minimind import normalize
from ..harness.registry import ToolError
from ..harness.tools import calculator, clock, converter
from ..harness.tools.verification import calculation_key
from ..pretraining.data import sha256_file
from ..reasoning.data import digest, group_split, prior_examples
from ..reasoning.sources import word_problem

RAW = ROOT / 'data/raw'
OUT = ROOT / 'data/processed/distill'
INSTANT = datetime(2025, 6, 4, 17, 19, 31, tzinfo=timezone.utc)
NUMBER = re.compile(r'\d+(?:\.\d+)?')


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def clean(text):
    text = unicodedata.normalize('NFKC', text).lower().replace('×', '*').replace('÷', '/')
    return re.sub(r'[\s,。!?;:、]+', '', text).rstrip('.')


def call(tool, **arguments):
    return {'tool': tool, 'arguments': arguments}


def arithmetic(goal, expression, gold, *, split=False):
    args = {'expression': expression}
    calculator.validate(args)
    result = calculator.calculate(args)
    if Fraction(result) != Fraction(str(gold)):
        return
    rule = route(goal)
    if rule.tool:
        if rule.tool != 'calculator' or calculation_key(rule.arguments) != calculation_key(args):
            return
        args = rule.arguments
    actions = [call('calculator', **args)]
    # 只拆有整数中间结果的两步应用题，不给教师提供算式或中间答案。
    if split and not rule.tool:
        tree = ast.parse(expression, mode='eval').body
        for side in ('left', 'right'):
            child = getattr(tree, side, None)
            if isinstance(child, ast.BinOp):
                first = ast.unparse(child).replace(' ', '')
                value = calculator.calculate({'expression': first})
                if not value.isdigit():
                    return
                setattr(tree, side, ast.Constant(int(value)))
                second = ast.unparse(tree).replace(' ', '')
                actions = [call('calculator', expression=e) for e in (first, second)]
                break
    return goal, actions, calculator.format_number(result) + rule.unit


def agent_math(row):
    goal = row['conversations'][1]['content'].strip()
    rule = route(goal)
    if rule.tool == 'calculator' and len(row['gt']) == 1:
        return arithmetic(goal, rule.arguments['expression'], row['gt'][0])


def minimind(row):
    turns = row['conversations']
    if [m['role'] for m in turns] != ['system', 'user', 'assistant', 'tool', 'assistant']:
        return
    if int(digest('42:' + compact(normalize(row)))[:16], 16) / 2**64 < 0.02:
        return  # 与已有 MiniMind 留出划分一致
    calls = json.loads(turns[2].get('tool_calls') or '[]')
    if len(calls) != 1:
        return
    fn = calls[0]['function']
    args = json.loads(fn['arguments'])
    goal = turns[1]['content'].strip()
    obs = json.loads(turns[3]['content'])
    if not isinstance(obs, dict) or 'error' in obs or not re.search('[一-龥]', goal):
        return
    if fn['name'] == 'calculate_math':
        expr = args['expression']
        if sorted(NUMBER.findall(goal)) == sorted(NUMBER.findall(expr)) and NUMBER.search(goal):
            return arithmetic(goal, expr, obs['result'])
    elif fn['name'] == 'get_current_time':
        # 只接受单一城市、单一意图；不复用原始对话里过时的时间戳。
        for clause in re.split(r'(?<=[？。！?！])|[，,；;]|\s+|顺便|然后', goal):
            query = re.sub(r'[呢呀啊吗嘛吧啦]+$', '', clean(clause))
            query = re.sub(r'^(?:麻烦|能否|可以|请|帮我|查一下|查下|告诉我|查询一下|告诉我一下)+', '', query)
            query = query.replace('的', '').replace('准确时间', '时间').replace('具体时间', '时间')
            query = query.replace('时间是什么时候', '时间').replace('时间是什么', '时间').replace('当前时间是多少', '当前时间')
            parsed = clock.match(query)
            if parsed and clock.ZONES[parsed['zone']] == args.get('timezone', 'Asia/Shanghai'):
                return clause, [call('datetime', **parsed)], clock.read_clock(parsed, instant=INSTANT)


def ape(row):
    if word_problem(row):
        return arithmetic(row['question_chinese'].strip(), row['equation'][2:], row['result'], split=True)


UNITS = {'kilometre': '千米', 'metre': '米', 'centimetre': '厘米', 'millimetre': '毫米',
         'tonne': '吨', 'kilogram': '千克', 'gram': '克', 'milligram': '毫克', 'day': '天',
         'hour': '小时', 'minute': '分钟', 'second': '秒', 'litre': '升', 'millilitre': '毫升'}
UNITS.update({key + 's': val for key, val in list(UNITS.items())})
UNITS.update({'km': '千米', 'm': '米', 'cm': '厘米', 'mm': '毫米', 't': '吨', 'kg': '千克',
              'g': '克', 'mg': '毫克', 'd': '天', 'h': '小时', 'min': '分钟', 's': '秒', 'l': '升', 'ml': '毫升'})
MEASURE = r'(\d{1,4}(?:\.\d{1,4})?|\d{1,4}/\d{1,4})(?: of an? | ?)([a-z]+)'
CONVERT = re.compile(rf'Convert {MEASURE} to ([a-z]+)\.')
WHAT = re.compile(rf'What is {MEASURE} in ([a-z]+)\?')
HOW = re.compile(rf'How many ([a-z]+) are there in {MEASURE}\?')


def conversion(row):
    """逐项翻译上游三种固定句式，不采样数字、不生成新题。"""
    q, a = row['question'], row['answer']
    if not q.startswith("b'") or not q.endswith("\\n'") or not re.fullmatch(r"b'\d{1,4}(?:\.\d{1,4})?\\n'", a):
        return
    q = q[2:-3]
    if found := CONVERT.fullmatch(q):
        v, src, dst = found.groups()
        template = '把{}{}换算成{}。'
    elif found := WHAT.fullmatch(q):
        v, src, dst = found.groups()
        template = '{}{}等于多少{}？'
    elif found := HOW.fullmatch(q):
        dst, v, src = found.groups()
        template = '{}{}里有多少{}？'
    else:
        return
    if src not in UNITS or dst not in UNITS or UNITS[src] == UNITS[dst] or not Fraction(v):
        return
    goal = template.format(v, UNITS[src], UNITS[dst])
    value = calculator.format_number(str(Fraction(v))) if '/' in v else v
    if '/' in value:
        return  # 工具的 value 仅支持十进制，不能舍入循环小数
    args = {'value': value, 'from': UNITS[src], 'to': UNITS[dst]}
    converter.validate(args)
    result = converter.convert(args)
    if Fraction(result.split()[0]) == Fraction(a[2:-3]):
        actions = [call('calculator', expression=v)] if '/' in v else []
        return goal, [*actions, call('convert', **args)], result


SOURCES = {'sft_t2t.jsonl': minimind, 'minimind_agent_rl_math.jsonl': agent_math,
           'rl_ape_train.parquet': ape, 'distill_conversion.parquet': conversion}


def records(path, counts):
    if path.suffix == '.jsonl':
        with path.open('rb') as stream:
            for n, line in enumerate(stream, 1):
                counts['read'] = n
                if path.name == 'sft_t2t.jsonl' and b'"tool_calls"' not in line:
                    continue
                yield n, json.loads(line)
    else:
        columns = ['question_chinese', 'equation', 'result'] if path.name == 'rl_ape_train.parquet' else None
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(8192, columns=columns):
                for row in batch.to_pylist():
                    counts['read'] += 1
                    yield counts['read'], row


def signature(action):
    args = action['arguments']
    if action['tool'] == 'calculator':
        return 'calc', calculation_key(args)
    if action['tool'] == 'convert':
        return 'convert', Fraction(args['value']), *(converter.UNITS[args[k].lower()] for k in ('from', 'to'))
    # 同一时区可有许多独立问法。时间问题按文本排除，不能禁掉整个时区。
    return None


def template(goal):
    return NUMBER.sub('#', re.sub(r'^(?:请问|请|帮我|麻烦|查询|告诉我)+', '', clean(goal)))


class Exclusions:
    def __init__(self):
        self.prompts, self.patterns, self.actions, self.refs = set(), set(), set(), set()
        suite = ROOT / 'data/eval/agent_zh.jsonl'
        with suite.open(encoding='utf-8') as stream:
            for line in stream:
                case = json.loads(line)
                self.patterns.add(template(case['messages'][0]['content']))
                self.actions.update(filter(None, map(signature, case['actions'])))
        paths = [*sorted(suite.parent.glob('*.jsonl')), RAW / 'ape210k_valid.jsonl', RAW / 'sft_heldout.parquet',
                 RAW / 'eval_tasks.parquet', OUT.parent / 'alignment/heldout.jsonl',
                 OUT.parent / 'sft_dialogues/evaluation.jsonl', OUT.parent / 'rl/validation.parquet',
                 OUT.parent / 'rl/train.parquet']
        self.files = {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}
        for path in paths:
            for turns in prior_examples(path):
                for text in turns:
                    self.prompts.update(clean(t) for t in text.splitlines() if t)
            if path.parent == OUT.parent / 'rl':
                self.refs.update(pq.read_table(path, columns=['source_ref']).column(0).to_pylist())

    def blocked(self, goal, actions, ref):
        return (ref in self.refs or clean(goal) in self.prompts or template(goal) in self.patterns
                or any(signature(a) in self.actions for a in actions))


def group_key(goal, actions):
    if actions[0]['tool'] == 'datetime':
        return digest('time:' + re.sub('[呢呀啊吗嘛吧啦]+$', '', template(goal)).replace('的', ''))
    if actions[-1]['tool'] == 'convert':
        # 同一对单位的相同换算（包括反向）不能跨集合。
        args = actions[-1]['arguments']
        dimension, scale = converter.UNITS[args['from']]
        return digest(f'{dimension}:{Fraction(args["value"]) * scale}')
    if len(actions) > 1 or not route(goal).tool:
        return digest('problem:' + template(goal))
    return digest(repr(signature(actions[0])))


def groups_for(tasks):
    """同题型、同物理量或同一整串数值动作传递合并，避免换了说法仍跨集。"""
    parent, owners, keys = {}, {}, {}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for task in tasks:
        actions = task['actions']
        key = group_key(task['goal'], actions)
        keys[task['source_ref']] = key
        parent.setdefault(key, key)
        if actions[0]['tool'] != 'datetime':
            path = tuple(map(signature, actions))
            a, b = root(key), root(owners.setdefault(path, key))
            parent[max(a, b)] = min(a, b)
    # 不直接用连通分量中最小的哈希值来抽验证集，避免大组更容易被划入验证集。
    merged = {root(key) for key in parent if key != root(key)}
    return {ref: digest('merged:' + root(k)) if root(k) in merged else k for ref, k in keys.items()}


def validation_groups(tasks, retained):
    """稀有时间意图按组留出。只从训练移到验证，绝不把已留出的题挪回训练。"""
    held = {t['group'] for t in tasks if group_split(t['group']) == 'validation'}
    clocks = defaultdict(set)
    for task in tasks:
        first = task['actions'][0]
        if first['tool'] == 'datetime' and task['source_ref'] in retained:
            clocks[first['arguments']['kind']].add(task['group'])
    for groups in clocks.values():
        if len(groups) >= 2 and not groups.intersection(held):
            held.add(min(groups))
    return held


def collect(exclusions, stats):
    tasks, conflicts = {}, set()
    for name, fn in SOURCES.items():
        counts = stats[name] = Counter()
        for n, row in records(RAW / name, counts):
            ref = f'{name}:{n}'
            if ref in exclusions.refs:
                counts['prior'] += 1
                continue
            try:
                item = fn(row)
            except (KeyError, ValueError, TypeError, ZeroDivisionError, ToolError):
                counts['malformed_or_unsupported'] += 1
                continue
            if item is None:
                continue
            goal, actions, expected = item
            if not goal or re.search(r'<\||[\x00-\x1f]|https?://|\d{12}', goal):
                continue
            if exclusions.blocked(goal, actions, ref):
                counts['prior'] += 1
                continue
            key = clean(goal)
            if key in tasks:
                counts['duplicate'] += 1
                other = tasks[key]
                if (other['expected'] != expected or list(map(signature, other['actions'])) != list(map(signature, actions))):
                    conflicts.add(key)
                continue
            tasks[key] = dict(goal=goal, actions=actions, expected=expected, source_ref=ref,
                              fail_once=int(digest(key)[:8], 16) % 6 == 0)
            counts['unique'] += 1
        counts['outside_scope'] = counts['read'] - sum(v for k, v in counts.items() if k != 'read')
        print(name, dict(counts), flush=True)
    for key in conflicts:
        stats[tasks.pop(key)['source_ref'].split(':')[0]]['conflict'] += 1
    return sorted(tasks.values(), key=lambda task: digest(task['goal']))


def write_candidates(folder, meta, tasks):
    groups = groups_for(tasks)
    for task in tasks:
        group = groups[task['source_ref']]
        task.update(group=group, split=group_split(group))
    (folder / 'candidates.json').write_text(compact({'meta': meta, 'tasks': tasks}), encoding='utf-8')


def prepare_sources(folder):
    exclusions, stats = Exclusions(), {}
    tasks = collect(exclusions, stats)
    if not tasks:
        raise ValueError('没有符合要求的原题。')
    meta = {'sources': stats, 'exclusions': exclusions.files,
            'raw_sha256': {name: sha256_file(RAW / name) for name in SOURCES}}
    write_candidates(folder, meta, tasks)
    print('候选任务：', len(tasks), Counter(a['actions'][0]['tool'] for a in tasks), flush=True)
