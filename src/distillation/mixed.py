"""构建可复查的混合蒸馏快照。训练、工具验证和能力保持验证互斥。"""

from collections import Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from filelock import SoftFileLock
import pyarrow as pa
import pyarrow.parquet as pq

from ..agents.router import route
from ..alignment.data import ROOT, load_sft_tokenizer
from ..pretraining.data import sha256_file
from ..reasoning.data import BAD, digest
from ..utils.generation import TOKENIZER, encode_history
from .reference import supplement
from .sources import Exclusions, OUT, RAW, clean, compact, template
from .verify import check
from .catalog import CATALOG, GLAIVE
from .corrections import FIXES, verified_rows
from .dynamic import extend, localize, verify_interfaces, within
from . import coverage, toolace, xlam

MIXED = OUT.parent / 'distill_mixed'
SFT = OUT.parent / 'sft_specialty/train.parquet'
REPLAY = {
    'chat': ('知识解释', '日常交流', '实用建议', '其他中文问答'),
    'dialogue': ('多轮记忆', '多轮交流', '多轮编号追问', '多轮修改', '多轮字段追问', '多轮 JSON 多字段修改'),
    'instruction': ('JSON结构化', '字段提取', '信息分类', '区分相近编号', '号码提取', '顺序读取'),
    'direct': ('翻译', '改写润色', '礼貌改写', '阅读理解'),
}
WEIGHTS = {'chat': 15, 'dialogue': 15, 'instruction': 15, 'direct': 10}
PARTS = ('train', 'validation', 'retention')


def valid_turns(turns):
    roles = [t['role'] for t in turns]
    if roles[:1] == ['system']:
        roles = roles[1:]
    return (bool(roles) and roles == ['user', 'assistant'] * (len(roles) // 2)
            and all(t['content'].strip() and '<|' not in t['content'] for t in turns))


def replay_rows(n_tools, blocked, tokenizer, ids, *, extra=False):
    """按任务分层抽取已有原始对话；同时限制长答案，避免长文主导 token 损失。"""
    quotas = {}
    for kind, tasks in REPLAY.items():
        for split, n in [('train', round(n_tools * WEIGHTS[kind] / 45)), ('retention', 0 if extra else 128)]:
            for i, task in enumerate(tasks):
                quotas[split, task] = n // len(tasks) + int(i < n % len(tasks))
    categories = {task: kind for kind, tasks in REPLAY.items() for task in tasks}
    rng = random.Random(73 if extra else 53)
    seen, references = set(), set()
    with pq.ParquetFile(SFT) as source:
        groups = list(range(source.num_row_groups))
        rng.shuffle(groups)
        for i in groups:
            table = source.read_row_group(i)
            active = {task for (_, task), count in quotas.items() if count}
            if not active:
                break
            # 避免把百万条历史对话一次展开成 Python 对象。
            indices = [j for j, t in enumerate(table['task'].to_pylist()) if t in active]
            rng.shuffle(indices)
            for j in indices:
                task = table['task'][j].as_py()
                if not (quotas['train', task] or quotas['retention', task]):
                    continue
                turns = table['messages'][j].as_py()
                if not valid_turns(turns) or any(BAD.search(t['content']) for t in turns):
                    continue
                users = [t['content'] for t in turns if t['role'] == 'user']
                kind = categories[task]
                if (kind == 'dialogue' and len(users) < 2) or route(users[-1]).tool:
                    continue
                group = digest('dialogue:' + clean(users[0]))
                split = 'retention' if int(group[:8], 16) % 10 == 0 else 'train'
                if not quotas[split, task] or group in seen:
                    continue
                if any(clean(q) in blocked.prompts or template(q) in blocked.patterns
                       or any(clean(line) in blocked.prompts for line in q.splitlines() if line.strip())
                       for q in users):
                    continue
                ref = f"{table['source'][j].as_py()}:{table['source_ref'][j].as_py()}"
                if ref in references or len(encode_history(turns[:-1], tokenizer, ids)) > 384:
                    continue
                target = tokenizer.encode(turns[-1]['content'], add_special_tokens=False).ids
                if not 1 <= len(target) <= 95:
                    continue
                seen.add(group)
                references.add(ref)
                quotas[split, task] -= 1
                yield split, dict(messages=turns, source_ref=ref, group=group, kind=kind, origin='sft_replay')
    if any(quotas.values()):
        print('以下任务不足配额，不复制凑数：', {str(k): n for k, n in quotas.items() if n})


def inputs(version='mixed-v2', *, expanded=False):
    paths = [OUT / 'manifest.json', SFT, SFT.parent / 'manifest.json', RAW / 'rl_ape_train.parquet']
    if version == 'mixed-v2':
        paths.extend([FIXES, CATALOG, GLAIVE])
    if expanded:
        paths.extend([xlam.SOURCE, xlam.TRANSLATIONS, toolace.SOURCE, coverage.RISA, coverage.MATH])
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}


def audit(parts):
    seen, groups, refs = set(), set(), set()
    for name in PARTS:
        rows = parts[name]
        if not rows:
            raise ValueError(f'{name} 为空')
        here, sources = set(), set()
        for row in rows:
            turns = row['messages']
            key = digest(compact([(t['role'], t['content']) for t in turns[:-1]]))
            if (not valid_turns(turns) or key in seen or row['group'] in groups or row['source_ref'] in refs
                    or (name == 'retention' and row['origin'] != 'sft_replay')
                    or (name == 'validation' and row['origin'] not in ('teacher', 'minimind_tools', 'clock_replay'))):
                raise ValueError(f"重复、分区交叉或角色异常：{name} {row['source_ref']}")
            seen.add(key)
            here.add(row['group'])
            sources.add(row['source_ref'])
        groups.update(here)
        refs.update(sources)


def add_coverage(parts, tasks, blocked, unseen, tokenizer, ids):
    """冻结原有三份留出数据，扩充部分只进入训练。记录最终实际使用的工具与字段。"""
    train = parts['train']
    start = len(train)
    reserved = {r['source_ref'] for rows in parts.values() for r in rows}
    for rows in parts.values():
        for row in rows:
            if row['origin'] == 'sft_replay':
                blocked.prompts.add(clean(next(t['content'] for t in row['messages'] if t['role'] == 'user')))
    blocked.refs.update(reserved)
    train.extend(xlam.verified_rows(blocked, unseen, tokenizer, ids))
    train.extend(toolace.verified_rows(blocked, unseen, tokenizer, ids))
    train.extend(coverage.chain_rows(tasks, blocked, tokenizer, ids))
    train.extend(coverage.clarification_rows(blocked, tokenizer, ids))
    # 第二次分层采样不改变第一次抽出的对话或验证集，也不重复使用其源行。
    for _, row in replay_rows(16364, blocked, tokenizer, ids, extra=True):
        if row['source_ref'] not in reserved:
            train.append(row)
    stats = Counter(r['origin'] for r in train[start:])
    names, keys = set(), set()
    for row in train:
        if row['kind'] in ('schema_single', 'schema_multi'):
            action = json.loads(row['messages'][-1]['content'])
            names.add(action['tool'])
            keys.update(action['arguments'])
    if not (stats['xlam_zh_verified'] and stats['unit_reference'] and stats['risa_request']):
        raise ValueError('缺少工具翻译、跨工具换算或澄清样本，不发布空扩充')
    report = dict(added=dict(stats), dynamic_tools=len(names), argument_names=len(keys))
    print('新来源与训练覆盖：', report, flush=True)
    return report


def prepare(folder):
    original = check(OUT)
    fingerprint = inputs(expanded=True)
    if (fingerprint[str(SFT.relative_to(ROOT))] != json.loads((SFT.parent / 'manifest.json').read_text())['train_sha256']
            or original['raw_sha256']['rl_ape_train.parquet'] != fingerprint['data/raw/rl_ape_train.parquet']):
        raise ValueError('原始训练文件与上游清单不符')
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    blocked = Exclusions()
    tasks = json.loads((OUT / 'candidates.json').read_text())['tasks']
    lookup = {t['source_ref']: t for t in tasks}
    parts = {key: [] for key in PARTS}
    accepted = set()
    for name in ('train', 'validation'):
        for row in pq.read_table(OUT / f'{name}.parquet').to_pylist():
            ref = row['source_ref']
            task = lookup[ref]
            kind = 'recovery' if task['fail_once'] else 'single' if len(task['actions']) == 1 else 'multi_tool'
            parts[name].append(dict(messages=row['messages'], source_ref=ref, group=task['group'],
                                    kind=kind, origin='teacher'))
            accepted.add(ref)
    parts['train'].extend(supplement(tasks, accepted, blocked, tokenizer, ids))
    for rows in parts.values():
        for row in rows:
            row['messages'] = localize(row['messages'])
            blocked.prompts.add(clean(json.loads(row['messages'][1]['content'])['目标']))
        # 本地工具始终保留完整轨迹，不能用缺少最后一步的样本做对照。
        over = {r['source_ref'] for r in rows if not within(r['messages'], tokenizer, ids)}
        rows[:] = [r for r in rows if r['source_ref'] not in over]
    train_refs = {r['source_ref'] for r in parts['train']}
    parts['train'].extend(r for r in verified_rows(tokenizer, ids) if r['source_ref'] in train_refs)
    blocked.prompts.update(clean(t['goal']) for t in tasks)
    dynamic, unseen = extend(parts, blocked, tokenizer, ids)
    for split, row in replay_rows(min(len(parts['train']), 24545), blocked, tokenizer, ids):
        parts[split].append(row)
    expansion = add_coverage(parts, tasks, blocked, unseen, tokenizer, ids)
    audit(parts)
    pq.write_table(pa.Table.from_pylist(unseen), folder / 'unseen.parquet', compression='zstd')
    meta = dict(format='mixed-v2', inputs=fingerprint, teacher=original['teacher'], dynamic=dynamic, expansion=expansion,
                unseen_sha256=sha256_file(folder / 'unseen.parquet'),
                tokenizer_sha256=original['tokenizer_sha256'], exclusions=original['exclusions'], splits={})
    for name, rows in parts.items():
        path = folder / f'{name}.parquet'
        pq.write_table(pa.Table.from_pylist(rows), path, compression='zstd')
        meta['splits'][name] = dict(rows=len(rows), sha256=sha256_file(path),
                                    kinds=Counter(r['kind'] for r in rows), origins=Counter(r['origin'] for r in rows))
        print(name, len(rows), meta['splits'][name]['kinds'], flush=True)
    (folder / 'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify(folder, tokenizer_path):
    meta = json.loads((folder / 'manifest.json').read_text())
    if (meta['format'] not in ('mixed-v1', 'mixed-v2')
            or meta['inputs'] != inputs(meta['format'], expanded='expansion' in meta)
            or sha256_file(tokenizer_path) != meta['tokenizer_sha256']
            or meta['exclusions'] != Exclusions().files):
        raise ValueError('上游数据、分词器或评测集已更改，请重新运行 mix')
    if meta['format'] == 'mixed-v2' and sha256_file(folder / 'unseen.parquet') != meta['unseen_sha256']:
        raise ValueError('未见工具评测集校验失败')
    parts = {}
    for name in PARTS:
        path = folder / f'{name}.parquet'
        summary = meta['splits'][name]
        if sha256_file(path) != summary['sha256']:
            raise ValueError(f'{name} 文件校验失败')
        rows = parts[name] = pq.read_table(path).to_pylist()
        if (len(rows) != summary['rows'] or Counter(r['kind'] for r in rows) != summary['kinds']
                or Counter(r['origin'] for r in rows) != summary['origins']):
            raise ValueError(f'{name} 统计不一致')
    audit(parts)
    if meta['format'] == 'mixed-v2':
        verify_interfaces(parts, pq.read_table(folder / 'unseen.parquet').to_pylist())
    return meta


def main():
    MIXED.mkdir(exist_ok=True)
    with SoftFileLock(str(OUT / '.prepare.lock'), timeout=0), SoftFileLock(str(MIXED / '.prepare.lock'), timeout=0):
        with TemporaryDirectory(dir=MIXED) as tmp:
            folder = Path(tmp)
            prepare(folder)
            verify(folder, TOKENIZER)
            for name in [*(f'{k}.parquet' for k in PARTS), 'unseen.parquet', 'manifest.json']:
                (folder / name).replace(MIXED / name)
    print('混合数据已验收：', MIXED)


if __name__ == '__main__':
    main()
