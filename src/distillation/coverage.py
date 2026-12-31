"""从训练分区提取有原始标注的跨工具任务、缺参澄清与无结果回复。"""

import ast
from collections import Counter
from fractions import Fraction
import json
import re
import unicodedata
from zipfile import ZipFile

from ..agents.prompts import message
from ..agents.router import route
from ..alignment.sources.math import MISSING_CONTEXT, equation_value
from ..harness.registry import ToolError
from ..harness.tools import calculator, converter
from .catalog import safe
from .dynamic import localize, within
from .sources import (NUMBER, RAW, call, clean, compact, digest, group_key, records, signature, template)
from .teacher import replay

RISA = RAW / 'risawoz_dst.zip'
MATH = RAW / 'math23k_train.json'
UNIT = '|'.join(sorted((k for k in converter.UNITS if not k.isascii() and k not in ('时', '分')),
                       key=lambda k: (-len(k), k)))


def clarification_rows(blocked, tokenizer, ids):
    """只用首轮有明确系统动作标注的真实对话，不把用户未给出的槽位填成默认值。"""
    with ZipFile(RISA) as archive:
        dialogs = json.loads(archive.read('task2-data-DST/dst_all_train10000.json'))
    for item in dialogs:
        if len(item['dialogue']) < 2:
            continue
        first, reply = item['dialogue'][:2]
        acts = {a[0] for a in reply['system_acts']}
        if not acts or acts - {'Request', 'General', 'Greeting'} or 'Request' not in acts:
            continue
        if first['domain'] in ('医疗', '医院', '诊疗'):
            continue
        goal, text = (re.sub(r'\s+', '', t) for t in (first['transcript'], reply['system_transcript']))
        ref = f"{RISA.name}:train:{item['dialogue_idx']}"
        if (not 8 <= len(goal) <= 140 or not 5 <= len(text) <= 90 or not safe(goal) or not safe(text)
                or not re.search('[?？]|哪|什么|几|多少|吗', text) or blocked.blocked(goal, [], ref)
                or re.search(r'医生|症状|诊断|看病|处方|用药|\d{7,}|电话|邮箱|证件', goal + text)):
            continue
        given = {(a[1], a[2]) for a in first['user_acts'] if a[0] == 'Inform'}
        if any((a[1], a[2]) in given for a in reply['system_acts'] if a[0] == 'Request'):
            continue
        msgs = [message('user', goal), message('assistant', text)]
        if within(msgs, tokenizer, ids):
            blocked.prompts.add(clean(goal))
            yield dict(messages=msgs, source_ref=ref, group=digest('clarify:' + template(goal)),
                       kind='clarify', origin='risa_request')


def conversion_chain(goal, equation, answer):
    """原式最后一步必须恰好是题面两单位的换算；用工具重算前缀并复核标注答案。"""
    q = unicodedata.normalize('NFKC', goal)
    expr = equation.removeprefix('x=').strip()
    if (not 8 <= len(q) <= 155 or MISSING_CONTEXT.search(q) or not safe(goal) or route(goal).tool
            or re.search(r'[%^=]|平方|立方|公顷|分米|微米|每秒|每小时|每分钟|时速|大约|保留|近似|至少|至多', q)
            or not re.fullmatch(r'[0-9()+*/. -]{5,66}', expr) or '**' in expr
            or not re.fullmatch(r'\d+(?:_\d{3})*(?:\.\d+|/\d+)?', answer)):
        return
    target = re.search(rf'(?:多少|几)({UNIT})(?![米克升])', q)
    if not target:
        return
    dst = target[1]
    sources = set(re.findall(rf'\d\s*({UNIT})', q[:target.start()]))
    if len(sources) != 1:
        return
    src, = sources
    dim, scale = converter.UNITS[src]
    dim2, scale2 = converter.UNITS[dst]
    if dim != dim2 or scale == scale2:
        return
    tree = ast.parse(expr, mode='eval').body
    if not isinstance(tree, ast.BinOp) or not isinstance(tree.op, (ast.Mult, ast.Div)):
        return
    prefix, factor = tree.left, tree.right
    if isinstance(tree.op, ast.Mult) and isinstance(prefix, ast.Constant):
        prefix, factor = factor, prefix
    if not isinstance(prefix, ast.BinOp) or not isinstance(factor, ast.Constant):
        return
    multiplier = Fraction(ast.get_source_segment(expr, factor))
    if (multiplier if isinstance(tree.op, ast.Mult) else 1 / multiplier) != scale / scale2:
        return
    calculation = ast.get_source_segment(expr, prefix).replace(' ', '')
    if not 1 <= len(re.findall(r'[+*/-]', calculation)) <= 3:
        return
    operands = Counter(NUMBER.findall(calculation))
    if operands - Counter(NUMBER.findall(q)) or equation_value('x=' + expr) != Fraction(answer.replace('_', '')):
        return
    args = {'expression': calculation}
    calculator.validate(args)
    value = calculator.format_number(calculator.calculate(args))
    if '/' in value or value.startswith('-'):
        return
    conversion = {'value': value, 'from': src, 'to': dst}
    converter.validate(conversion)
    expected = converter.convert(conversion)
    if Fraction(expected.split()[0]) == Fraction(answer.replace('_', '')):
        return [call('calculator', **args), call('convert', **conversion)], expected


def math_records():
    name = 'rl_ape_train.parquet'
    for n, row in records(RAW / name, Counter()):
        yield f'{name}:{n}', row['question_chinese'], row['equation'], row['result']
    # Math23K 为连续多行对象，按原始题号追溯，保留可精确验算的分数答案。
    with MATH.open(encoding='utf-8') as stream:
        buf = []
        for line in stream:
            buf.append(line)
            if line.rstrip() == '}':
                row = json.loads(''.join(buf))
                yield f"{MATH.name}#id={row['id']}", row['original_text'], row['equation'], row['ans']
                buf.clear()
        if ''.join(buf).strip():
            raise ValueError('Math23K 原始记录不完整')


def chain_rows(tasks, blocked, tokenizer, ids):
    held = [t for t in tasks if t['split'] == 'validation']
    reserved = {group_key(t['goal'], t['actions']) for t in held}
    paths = {tuple(map(signature, t['actions'])) for t in tasks}
    for ref, goal, eq, gold in math_records():
        goal = goal.strip()
        if not re.search(r'(多少|几)(?:' + UNIT + ')', goal) or blocked.blocked(goal, [], ref):
            continue
        try:
            item = conversion_chain(goal, eq, gold)
            if not item:
                continue
            actions, result = item
            group = group_key(goal, actions)
            path = tuple(map(signature, actions))
            if group in reserved or path in paths or blocked.blocked(goal, actions, ref):
                continue
            task = dict(goal=goal, actions=actions, expected=result, source_ref=ref, fail_once=False)
            trace = [localize(history + [message('assistant', compact(target))]) for history, target in replay(task)]
            if not all(within(msgs, tokenizer, ids) for msgs in trace):
                continue
        except (ToolError, SyntaxError, TypeError, ValueError, ArithmeticError):
            continue
        blocked.prompts.add(clean(goal))
        paths.add(path)
        for msgs in trace:
            yield dict(messages=msgs, source_ref=ref, group=group, kind='multi_tool', origin='unit_reference')
