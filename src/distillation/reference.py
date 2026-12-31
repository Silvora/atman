"""从 APE 原题、原式和原答案补足工具停止和跨工具轨迹，不把它们计为教师输出。"""

import ast
from collections import Counter
from fractions import Fraction
import re
import unicodedata

from ..agents.router import route
from ..harness.registry import ToolError
from ..harness.tools import calculator, converter
from ..reasoning.sources import DIGITS, MISSING_CONTEXT, UNSUITABLE, equation_value
from .sources import RAW, call, clean, compact, digest, group_key, group_split, records, signature
from .teacher import fits, replay


def reference(row):
    """每个算式叶节点都必须在题面出现；换算倍率只能由题中明确给出的单位确定。"""
    goal = row['question_chinese'].strip()
    q = unicodedata.normalize('NFKC', goal)
    eq, gold = row['equation'], row['result']
    if (not 10 <= len(q) <= 160 or not re.search('多少|几|多重|多长|多远', q)
            or MISSING_CONTEXT.search(goal) or UNSUITABLE.search(q) or '<|' in q
            or not re.fullmatch(r'x=[0-9()+*/-]{3,48}', eq) or not re.fullmatch('[0-9]{1,6}', gold)):
        return
    n = len(re.findall(r'[-+*/]', eq))
    if n not in (1, 2, 3) or route(goal).tool or equation_value(eq) != Fraction(gold):
        return
    operands = Counter(DIGITS.findall(eq))
    numbers = Counter(DIGITS.findall(q))
    if numbers - operands or sum(operands.values()) != n + 1:
        return
    actions = []
    tree = ast.parse(eq[2:], mode='eval').body
    if n == 2:
        # 如「2 吨 + 3000 千克」：先换算，再让计算器使用真实的换算结果。
        units = re.findall(r'([0-9]+)(' + converter.UNIT + r')', q)
        if len(units) != 2 or len(numbers) != 2 or sum((operands - numbers).values()) != 1:
            return
        for side in ('left', 'right'):
            child = getattr(tree, side, None)
            if not isinstance(child, ast.BinOp) or not isinstance(child.op, (ast.Mult, ast.Div)):
                continue
            (value, src), (other, dst) = sorted(units, key=lambda pair: pair[0] not in DIGITS.findall(ast.unparse(child)))
            if (not re.search(r'(?:几|多少|多重|多长)' + dst, q) or src == dst
                    or not isinstance(tree.op, (ast.Add, ast.Sub))
                    or ast.unparse(tree.right if side == 'left' else tree.left) != other):
                return
            args = {'value': value, 'from': src, 'to': dst}
            converter.validate(args)
            result = converter.convert(args).split()[0]
            if not result.isdigit() or calculator.calculate({'expression': ast.unparse(child)}) != result:
                return
            actions.append(call('convert', **args))
            setattr(tree, side, ast.Constant(int(result)))
            break
        if not actions:
            return
    elif operands != numbers:
        return

    def solve(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node
        if not isinstance(node, ast.BinOp):
            raise ValueError('需要二元算式')
        node.left, node.right = solve(node.left), solve(node.right)
        args = {'expression': ast.unparse(node).replace(' ', '')}
        calculator.validate(args)
        result = calculator.calculate(args)
        if not result.isdigit() or len(result) > 8:
            raise ValueError('跳过需要舍入或超长的中间值')
        actions.append(call('calculator', **args))
        return ast.Constant(int(result))

    if str(solve(tree).value) == gold and len(set(map(signature, actions))) == n:
        return goal, actions, gold


def supplement(tasks, accepted, exclusions, tokenizer, ids):
    # 原验证分组和整串动作永久保留；只用训练分区中未采用的题，不改写问题或复制轨迹。
    held = [t for t in tasks if t['split'] == 'validation']
    prompts = {clean(t['goal']) for t in tasks if t['source_ref'] in accepted or t['split'] == 'validation'}
    groups = {group_key(t['goal'], t['actions']) for t in held}
    paths = {tuple(map(signature, t['actions'])) for t in held}
    name = 'rl_ape_train.parquet'
    limits = {'single': 3650, 'recovery': 1140, 'chain': 600, 'convert': 600}
    counts = Counter()
    for index, row in records(RAW / name, Counter()):
        ref = f'{name}:{index}'
        if ref in accepted or ref in exclusions.refs:
            continue
        try:
            item = reference(row)
            if not item:
                continue
            goal, actions, gold = item
            group = group_key(goal, actions)
            key = clean(goal)
            kind = {1: 'single', 2: 'convert', 3: 'chain'}[len(actions)]
            if kind == 'single' and int(digest(key)[:8], 16) % 5 == 0:
                kind = 'recovery'
            if (counts[kind] >= limits[kind] or key in prompts or group in groups or group_split(group) != 'train'
                    or tuple(map(signature, actions)) in paths or exclusions.blocked(goal, actions, ref)):
                continue
            task = dict(goal=goal, actions=actions, expected=gold, group=group, source_ref=ref,
                        fail_once=kind == 'recovery')
            trace = replay(task)
            if not fits(trace, tokenizer, ids):
                continue
        except (ToolError, ValueError, SyntaxError, ZeroDivisionError, TypeError, OverflowError):
            continue
        prompts.add(key)
        counts[kind] += len(trace)
        for history, target in trace:
            yield dict(messages=history + [dict(role='assistant', content=compact(target))],
                       group=group, source_ref=ref, origin='ape_reference',
                       kind='multi_tool' if len(actions) > 1 else kind)
    print('公开标注补充（按决策）：', dict(counts), flush=True)
