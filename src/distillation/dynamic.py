"""动态工具与独立未见接口集。只在完整输入、完整监督目标都能放入窗口时使用该步。"""

from collections import Counter
import json
import re

import pyarrow.parquet as pq

from ..agents.autonomy import parse_action
from ..agents.prompts import local_history, message
from ..harness.registry import ToolError
from ..harness.tools import clock
from ..reasoning.data import digest
from ..utils.generation import encode_history
from .catalog import CATALOG, CN, GLAIVE, decisions, loads, safe
from .sources import INSTANT, OUT, call, clean, compact, template
from .teacher import replay


def within(turns, tokenizer, ids):
    target = turns[-1]['content']
    tokens = tokenizer.encode(target, add_special_tokens=False).ids
    return (0 < len(tokens) < 128 and tokenizer.decode(tokens, skip_special_tokens=False) == target
            and len(encode_history(turns[:-1], tokenizer, ids)) <= 384)


def localize(turns):
    return local_history(turns, json.loads(turns[1]['content'])['可用工具'])


def heldout_candidates(blocked):
    """外部题库不参加训练、选权重或生成纠错；只测原始首条直接调用。"""
    seen = set()
    for i, row in enumerate(loads(GLAIVE.read_text(encoding='utf-8')), 1):
        turns = row['conversations']
        if [m['from'] for m in turns[:3]] != ['human', 'function_call', 'observation']:
            continue
        q = turns[0]['value'].strip()
        if not safe(q) or not CN.search(q) or clean(q) in seen or blocked.blocked(q, [], ''):
            continue
        try:
            action = loads(turns[1]['value'])
            calls = [(action['name'], action['arguments'], '')]
            _, msgs = decisions(q, row['tools'], calls)[0]
        except (ValueError, TypeError, AttributeError, KeyError):
            continue
        seen.add(clean(q))
        yield q, dict(source_ref=f'{GLAIVE.name}:{i}', group=digest('test:' + template(q)),
                      origin='glaive_heldout', kind='unseen', messages=msgs)


def extras(goal, trace, answer):
    """仅对原文可核对的短结果做转述；不把外部返回值当成实时知识或工具动作。"""
    if not CN.search(goal) or not safe(answer) or not CN.search(answer) or len(answer) > 120:
        return
    state = loads(trace[-1][1][1]['content'])
    results = [r['result'] for r in state['已完成']]
    if not results or any(s in answer for s in ('我无法', '抱歉', 'MiniMind', 'Jingyaogong')):
        return
    numbers = set(re.findall(r'\d+(?:\.\d+)?', answer))
    observed = set(re.findall(r'\d+(?:\.\d+)?', ' '.join(results)))
    if not numbers.intersection(observed) or not numbers <= observed.union(re.findall(r'\d+(?:\.\d+)?', goal)):
        return
    return [message('system', '只根据这次提供的工具记录简短回答，不调用工具。'),
            message('user', compact({'目标': goal, '工具记录': state['已完成']})), message('assistant', answer)]


def catalog_rows(row):
    goal, ref = row['goal'], row['ref']
    if row['type'] == 'clock':
        args = loads(row['data'])
        task = dict(goal=goal, source_ref=ref, fail_once=False, actions=[call('datetime', **args)],
                    expected=clock.read_clock(args, instant=INSTANT))
        try:
            steps = replay(task)
        except ValueError:
            return
        for history, target in steps:
            yield 'local_time', localize(history + [message('assistant', compact(target))])
        return
    if row['type'] == 'negative':
        specs, answer = loads(row['data'])
        if not re.search('无法|不能|请提供|未提供|能否提供', answer):
            return
        kind = 'clarify' if re.search('请提供|能否提供', answer) else 'unavailable'
        yield kind, [message('system', '工具或信息不足时请说明限制或询问缺失信息，不编造结果。可用工具：'
                             + compact(specs)), message('user', goal), message('assistant', answer)]
        return
    trace, answer = loads(row['data'])
    for kind, msgs in trace:
        yield kind, msgs
    summary = extras(goal, trace, answer)
    if summary:
        yield 'tool_summary', summary


def extend(parts, blocked, tokenizer, ids):
    table = pq.read_table(CATALOG)
    original = loads((OUT / 'manifest.json').read_text())
    meta = table.schema.metadata
    if (meta[b'source'].decode() != original['raw_sha256']['sft_t2t.jsonl']
            or meta[b'exclusions'].decode() != digest(compact(blocked.files))):
        raise ValueError('工具语料来源已变化，请重新整理')
    tests = list(heldout_candidates(blocked))
    blocked.patterns.update(template(goal) for goal, _ in tests)
    reserved = {r['source_ref'] for rows in parts.values() for r in rows}
    stats, used_names, zones = Counter(), set(), Counter()
    rows = table.to_pylist()
    for row in sorted(rows, key=lambda r: r['type'] != 'clock'):
        goal, ref = row['goal'], row['ref']
        if ref in reserved or blocked.blocked(goal, [], ref):
            continue
        group = digest('api:' + template(goal))
        split = 'validation' if int(group[:8], 16) % 40 == 0 else 'train'
        kinds = []
        for kind, msgs in catalog_rows(row):
            if not within(msgs, tokenizer, ids):
                stats['outside_budget'] += 1
                continue
            if kind.startswith('schema_'):
                used_names.update(loads(msgs[1]['content'])['可用工具'])
            if kind == 'local_time' and not kinds:
                zones[loads(row['data'])['zone']] += 1
            kinds.append(kind)
            parts[split].append(dict(messages=msgs, group=group, source_ref=ref, kind=kind,
                                     origin='clock_replay' if kind == 'local_time' else 'minimind_tools'))
        if kinds:
            blocked.prompts.add(clean(goal))
            reserved.add(ref)
            if row['type'] == 'actions':
                steps = len(loads(row['data'])[0])
                stats['full_trace' if len([k for k in kinds if k.startswith('schema_')]) == steps
                      else 'partial_trace'] += 1
    # 一个工具名只要在训练/验证的候选清单里出现过，就不能再称为未见接口。
    unseen = [r for _, r in tests if loads(r['messages'][-1]['content'])['tool'] not in used_names
              and within(r['messages'], tokenizer, ids)]
    stats.update(tool_names=len(used_names), unseen=len(unseen))
    report = dict(source=json.loads(meta[b'stats']), coverage=dict(stats), clock_zones=dict(zones))
    print('动态工具数据：', report, flush=True)
    if not unseen or not stats['full_trace']:
        raise ValueError('缺少未见工具或完整轨迹')
    return report, unseen


def verify_interfaces(parts, unseen):
    """直接检查最终文件；不依赖构建期间的候选计数，也不把答案交给模型。"""
    if not unseen:
        raise ValueError('未见工具集为空')
    names = {loads(r['messages'][-1]['content'])['tool'] for r in unseen}
    goals = {template(loads(r['messages'][1]['content'])['目标']) for r in unseen}
    for rows in parts.values():
        for row in rows:
            turns = row['messages']
            if row['origin'] == 'sft_replay' or row['kind'] in ('clarify', 'unavailable'):
                if any(template(t['content']) in goals for t in turns if t['role'] == 'user'):
                    raise ValueError('留出题模板出现在对话中')
                continue
            state = loads(turns[1]['content'])
            if template(state['目标']) in goals:
                raise ValueError('留出题模板出现在工具轨迹中')
            if row['kind'] == 'tool_summary':
                continue
            available = state['可用工具']
            if names.intersection(available):
                raise ValueError('未见工具出现在候选清单中')
            try:
                action = parse_action({'answer': turns[-1]['content'], 'stopped': True})
            except ToolError as exc:
                raise ValueError(f"{row['source_ref']} 动作协议异常") from exc
            if action is None:
                if not state['已完成'] or state['错误']:
                    raise ValueError('无成功结果时不能结束')
            elif action.tool not in available:
                raise ValueError('目标动作不在候选工具中')
