"""准备数据、独立复核和训练前共用的轨迹验收规则。"""

from collections import Counter
from itertools import groupby
import json

import pyarrow.parquet as pq

from ..alignment.data import load_sft_tokenizer
from ..pretraining.data import sha256_file
from ..utils.generation import TOKENIZER
from .sources import Exclusions, INSTANT, clean, groups_for, validation_groups
from .teacher import CHAIN_PROMPT, INSTRUCTION, PINS, TEACHER, accepts, fits, make_row, replay


def check_trace(task, rows, tokenizer, ids):
    trace = replay(task)
    if len(rows) != len(trace) or not fits(trace, tokenizer, ids):
        raise ValueError('轨迹不完整或超过学生上下文')
    for i, (row, (history, target)) in enumerate(zip(rows, trace, strict=True), 1):
        raw = row['teacher_reply']
        if not accepts(raw, target) or row != make_row(task, i, history, target, raw):
            raise ValueError(f"{task['source_ref']} 第 {i} 次决策与教师或运行时不符")


def check(folder, tokenizer_path=None):
    tokenizer_path = tokenizer_path or TOKENIZER
    meta = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    candidates = folder / 'candidates.json'
    if (meta['candidates_sha256'] != sha256_file(candidates) or meta['tokenizer_sha256'] != sha256_file(tokenizer_path)
            or meta['teacher_files_sha256'] != sha256_file(PINS) or meta['teacher'] != TEACHER.name
            or meta['instruction'] != INSTRUCTION or meta['chain_instruction'] != CHAIN_PROMPT
            or meta['clock_utc'] != INSTANT.isoformat()):
        raise ValueError('候选数据、教师配置或分词器已变化')
    exclusions = Exclusions()
    if meta['exclusions'] != exclusions.files:
        raise ValueError('评测集或前序划分已变化，需重新排重')
    source = json.loads(candidates.read_text(encoding='utf-8'))
    tasks = {t['source_ref']: t for t in source['tasks']}
    if len(tasks) != len(source['tasks']) or any(meta[k] != v for k, v in source['meta'].items()):
        raise ValueError('候选题来源记录不一致')
    tokenizer, ids = load_sft_tokenizer(tokenizer_path)
    assignments = groups_for(source['tasks'])
    prompts, groups, retained = set(), set(), set()
    for name in ('train', 'validation'):
        file = folder / f'{name}.parquet'
        summary = meta['splits'][name]
        if summary['sha256'] != sha256_file(file):
            raise ValueError(f'{name} 文件校验失败')
        rows = pq.read_table(file).to_pylist()
        seen, types, sources = set(), Counter(), Counter()
        for ref, trace in groupby(rows, key=lambda row: row['source_ref']):
            task = tasks[ref]
            goal, actions = task['goal'], task['actions']
            group = assignments[ref]
            if (task['group'] != group or task['split'] != name or group in groups
                    or clean(goal) in prompts or exclusions.blocked(goal, actions, ref)):
                raise ValueError(f'{ref}：命中留出题、重复题或分组错误')
            prompts.add(clean(goal))
            retained.add(ref)
            seen.add(group)
            check_trace(task, list(trace), tokenizer, ids)
            types[' → '.join(a['tool'] for a in actions)] += 1
            sources[ref.split(':')[0]] += 1
        groups.update(seen)
        phases = Counter(r['phase'] for r in rows)
        tools = Counter(r['tool'] for r in rows if r['phase'] == 'call')
        if (not rows or len(rows) != summary['rows'] or sum(types.values()) != summary['tasks']
                or phases != summary['phases'] or tools != summary['tools'] or sources != summary['sources']):
            raise ValueError(f'{name} 统计与清单不一致')
        print(f'{name}：{sum(types.values()):,} 道，{len(rows):,} 次决策，{dict(phases)}\n  {dict(types)}')
        available = {' → '.join(a['tool'] for a in t['actions']) for t in tasks.values() if t['split'] == name}
        for missing in sorted(available - types.keys()):
            if ' → ' in missing:
                raise ValueError(f'{name} 缺少完整的 {missing} 轨迹，无法验证多步决策')
            print(f'注意：{name} 没有通过筛选的 {missing} 单步样本。')
    held = validation_groups(source['tasks'], retained)
    if any((t['group'] in held) != (t['split'] == 'validation') for t in tasks.values()):
        raise ValueError('分组划分与留出规则不一致')
    if len(prompts) != meta['screening']['accepted'] or sum(meta['screening'].values()) != len(tasks):
        raise ValueError('教师筛选计数不一致')
    print('校验通过：全部轨迹已执行，未命中留出规则，训练与验证组无交叉。')
    return meta
