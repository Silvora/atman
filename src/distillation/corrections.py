"""离线故障注入：校验器必须确实拒绝坏动作，教师独立给出正确修复才收录。"""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import SoftFileLock
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ..agents.prompts import local_history, message
from ..alignment.data import load_sft_tokenizer
from ..harness.registry import ToolError
from ..harness.tools.verification import LocalTools
from ..pretraining.data import sha256_file
from ..utils.generation import TOKENIZER
from .sources import INSTANT, OUT, compact, digest
from .teacher import Teacher, accepts, fits

FIXES = OUT / 'corrections.parquet'


def correction(row):
    target = json.loads(row['messages'][-1]['content'])
    state = json.loads(row['messages'][1]['content'])
    if 'tool' not in target or state['错误'] or '待修正' in state:
        return
    tool, args = target['tool'], target['arguments']
    broken = dict(args)
    choice = int(digest(row['source_ref'] + str(row['step']))[:8], 16)
    if choice % 3 == 0 and tool == 'convert':
        broken['to'] = '米' if args['to'] not in ('米', '厘米', '毫米', '公里', '千米') else '秒'
    else:
        del broken[list(args)[choice % len(args)]]
    tools = LocalTools(INSTANT)
    try:
        tools.execute(tool, broken)
    except ToolError as exc:
        if exc.code not in ('invalid_arguments', 'incompatible_units'):
            return
        state.update(错误=exc.code, 待修正={'tool': tool, 'arguments': broken})
    else:
        return
    tools.execute(tool, args)
    history = local_history([row['messages'][0], message('user', compact(state))], state['可用工具'])
    return history, target


def prepare(device):
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    candidates = []
    for row in pq.read_table(OUT / 'train.parquet').to_pylist():
        # 仅在训练分区的正常调用上注入参数错误，不复用已有的报错状态。
        if row['phase'] != 'call':
            continue
        item = correction(row)
        if item and fits([item], tokenizer, ids):
            candidates.append((row, *item))
    candidates.sort(key=lambda r: len(r[1][1]['content']))
    print('待教师独立纠错：', len(candidates), flush=True)
    teacher = Teacher(device)
    accepted, errors = [], Counter()
    batch = 96 if device.startswith('cuda') else 4
    for start in range(0, len(candidates), batch):
        chunk = candidates[start:start + batch]
        answers = teacher.respond([history for _, history, _ in chunk])
        for (row, history, target), raw in zip(chunk, answers, strict=True):
            if accepts(raw, target):
                errors[json.loads(history[-1]['content'])['错误']] += 1
                accepted.append(dict(source_ref=row['source_ref'], step=row['step'], teacher_reply=raw))
        if start % (batch * 5) == 0:
            print(start + len(chunk), '条已复核，接受', len(accepted), flush=True)
    if not accepted:
        raise ValueError('没有可核验的纠错轨迹')
    with TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / FIXES.name
        table = pa.Table.from_pylist(accepted).replace_schema_metadata({'train': sha256_file(OUT / 'train.parquet')})
        pq.write_table(table, path, compression='zstd')
        path.replace(FIXES)
    print('已保存教师纠错：', dict(errors), flush=True)


def verified_rows(tokenizer, ids):
    table = pq.read_table(FIXES)
    if table.schema.metadata[b'train'].decode() != sha256_file(OUT / 'train.parquet'):
        raise ValueError('教师训练划分已更新，请重新生成纠错数据')
    source = {(r['source_ref'], r['step']): r for r in pq.read_table(OUT / 'train.parquet').to_pylist()}
    for row in table.to_pylist():
        original = source[row['source_ref'], row['step']]
        history, target = correction(original)
        if not fits([(history, target)], tokenizer, ids) or not accepts(row['teacher_reply'], target):
            raise ValueError('纠错轨迹验证失败')
        yield dict(source_ref=row['source_ref'], group=original['group'], origin='teacher_repair',
                   kind='repair', messages=history + [message('assistant', compact(target))])


if __name__ == '__main__':
    with SoftFileLock(str(OUT / '.prepare.lock'), timeout=0):
        prepare('cuda:0' if torch.cuda.is_available() else 'cpu')
