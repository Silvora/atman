"""CPU 推理小样本验收：同一题逐条运行，不把量化后的副本写回训练目录。"""

from datetime import datetime
import json
from statistics import median
from time import perf_counter

import torch

from ..harness.inference import ROOT, Inference
from ..pretraining.data import sha256_file
from ..utils.generation import exact_answer
from .agent import RecordedInference, evaluate_case, load_cases
from .report import write_json


def weight_bytes(model):
    # parameters() 去重共享词表；动态量化的 packed 权重不在 parameters() 中。
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    for layer in model.modules():
        if isinstance(layer, torch.ao.nn.quantized.dynamic.Linear):
            w = layer.weight()
            total += w.numel() * w.element_size()
    return total


def measure(size, checkpoint, cases, instant, int8, tools):
    adapter = (RecordedInference if tools else Inference)(size, checkpoint, 'cpu', int8=int8)
    adapter.last_only = True
    adapter.load()
    if tools:
        adapter.decisions = []
    adapter(cases[0]['messages'], limit=1)  # 不计入冷启动。
    timings, correct, outputs = [], 0, []
    for case in cases:
        start = perf_counter()
        if tools:
            row = evaluate_case(case, adapter, instant)
            correct += int(row['scores']['task_success'])
        else:
            row = adapter(case['messages'], limit=64)
            correct += int(row['stopped'] and exact_answer(case, row['answer']))
        timings.append((perf_counter() - start) * 1000)
        outputs.append(row['answer'])
    return {'weight_bytes': weight_bytes(adapter.model), 'median_ms': round(median(timings), 2),
            'correct': correct, 'total': len(cases)}, outputs


def run(size, rl, student, output, config):
    instant = datetime.fromisoformat(config['agent']['clock_utc'])
    cases = [json.loads(line) for line in (ROOT / config['model']['suite']).read_text().splitlines()]
    tools = load_cases(ROOT / config['agent']['suite'], instant)
    result = {'size': size, 'device': 'cpu', 'engine': torch.backends.quantized.engine,
              'metric': 'warm, batch=1, weight payload without allocator or packing overhead'}
    for name, checkpoint, rows in [('chat', rl, [row for row in cases if 'expected' in row][::3]),
                                   ('tools', student, tools[::4])]:
        group = result[name] = {'sha256': sha256_file(checkpoint), 'case_ids': [c['id'] for c in rows]}
        group['fp32'], base = measure(size, checkpoint, rows, instant, False, name == 'tools')
        group['int8'], reduced = measure(size, checkpoint, rows, instant, True, name == 'tools')
        group['same_outputs'] = sum(a == b for a, b in zip(base, reduced, strict=True))
        group['speedup'] = round(group['fp32']['median_ms'] / group['int8']['median_ms'], 2)
        print(size, name, group, flush=True)
    write_json(output, result)
