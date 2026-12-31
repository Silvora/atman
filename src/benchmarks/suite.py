"""独立保存蒸馏复测，防止覆盖 RL 基线或把两种权重的成绩混在一起。"""

import json

from ..harness.inference import ROOT
from ..pretraining.data import sha256_file
from ..utils.training_config import DISTILL_CONFIG, load_config
from .report import write_json


def run_suite(task, size, device, config):
    folder = ROOT / config['output_dir'] / task
    rl = ROOT / config['checkpoints'][size]
    student = ROOT / load_config(ROOT / DISTILL_CONFIG, size)['output_dir'] / 'best.pt'
    if task == 'system':
        from .system import run
        return run(size, device, rl, student, folder / f'system_{size}.json')
    if task == 'int8':
        from .quantization import run
        if device not in (None, 'cpu'):
            raise ValueError('INT8 仅支持 CPU')
        return run(size, rl, student, folder / f'int8_{size}.json', config)

    from . import agent, model
    import torch
    state = torch.load(student, map_location='cpu', mmap=True, weights_only=True)
    if state.get('stage') != 'distill' or state.get('parent_sha256') != sha256_file(rl):
        raise ValueError('蒸馏权重与所选 RL 基线不匹配')
    del state
    fingerprint = sha256_file(student)
    results = {}
    data_dir = ROOT / load_config(ROOT / DISTILL_CONFIG, size)['data_dir']
    if (data_dir / 'unseen.parquet').is_file():
        from .unseen import run as unseen
        summary = unseen(size, student, data_dir, folder / f'unseen_{size}.json', device)
        results['unseen'] = {'summary': summary, 'suite_sha256': sha256_file(data_dir / 'unseen.parquet')}
    for key, path in {'agent': config['agent']['suite'], 'model': config['model']['suite'],
                      **config['retention']}.items():
        output = folder / f'{key}_{size}.json'
        bench = agent if key == 'agent' else model
        settings = config['agent' if key == 'agent' else 'model'].copy()
        settings.pop('suite')
        bench.run(size=size, device=device, checkpoint=student, output=output, suite=ROOT / path, **settings)
        report = json.loads(output.read_text(encoding='utf-8'))
        if report['meta']['checkpoint_sha256'] != fingerprint:
            raise RuntimeError('评测期间模型已被替换，不能合并报告')
        results[key] = {'summary': report['summary'], 'suite_sha256': report['meta']['suite_sha256']}
    write_json(folder / f'summary_{size}.json', {'checkpoint_sha256': fingerprint, 'results': results})
