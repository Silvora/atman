"""未见工具：只测首个调用，参数按字符串严格比较，不执行任何外部工具。"""

import json

import pyarrow.parquet as pq

from ..harness.inference import Inference
from ..pretraining.data import sha256_file
from ..utils.generation import evaluate_batch
from .metrics import decision, rate
from .report import metadata, write_report


def summarize(rows):
    return {'cases': len(rows), 'distinct_tools': len({r['target']['tool'] for r in rows}),
            **{key: rate(sum(r[key] for r in rows), len(rows)) for key in ('valid', 'tool_correct', 'exact')}}


def run(size, checkpoint, folder, output, device):
    path = folder / 'unseen.parquet'
    manifest = json.loads((folder / 'manifest.json').read_text())
    if sha256_file(path) != manifest['unseen_sha256']:
        raise ValueError('未见接口评测数据已变化')
    model = Inference(size, checkpoint, device, stage='distill')
    model.load()
    meta = metadata(checkpoint, path, 128, model.device)
    examples = pq.read_table(path).to_pylist()
    results = []
    for i in range(0, len(examples), 24):
        batch = examples[i:i+24]
        inputs = [{'messages': r['messages'][:-1]} for r in batch]
        replies = evaluate_batch(inputs, model.model, model.tokenizer, model.ids, 128, model.device, last_only=True)
        for item, reply in zip(batch, replies, strict=True):
            target = json.loads(item['messages'][-1]['content'])
            state = json.loads(item['messages'][1]['content'])
            parsed = decision(reply)
            valid = parsed['format'] == 'call' and parsed['tool'] in state['可用工具']
            correct = valid and parsed['tool'] == target['tool']
            results.append(dict(id=item['source_ref'], category='有干扰项' if len(state['可用工具']) > 1 else '单候选',
                                target=target, decision=parsed, valid=valid, tool_correct=correct,
                                exact=correct and parsed['arguments'] == target['arguments']))
    summary = write_report(output, meta, results, summarize)
    print('未见接口首步：', summary, flush=True)
    return summary
