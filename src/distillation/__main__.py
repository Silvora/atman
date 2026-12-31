"""蒸馏数据入口：生成并验收，或在无 GPU、无教师权重时独立复核。"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import SoftFileLock, Timeout
import torch

from .sources import OUT, prepare_sources
from .teacher import infer
from .verify import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'check'])
    parser.add_argument('device', nargs='?', default='0', help='单个 GPU 编号或 cpu')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        with SoftFileLock(str(OUT / '.prepare.lock'), timeout=0):
            if args.action == 'prepare':
                cpu = args.device == 'cpu'
                if not cpu:
                    if not args.device.isdecimal():
                        parser.error('只支持单个 GPU 编号或 cpu')
                    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
                    if not torch.cuda.is_available():
                        parser.error('CUDA 不可用，请检查设备编号或显式指定 cpu')
                batch = 4 if cpu else min(192, max(1, (torch.cuda.mem_get_info()[0] // 2**30 - 12) * 3))
                # 先在同一文件系统生成并全量复核，失败时保留上一份可用数据。
                with TemporaryDirectory(dir=OUT) as temp:
                    folder = Path(temp)
                    prepare_sources(folder)
                    infer(folder, 'cpu' if cpu else 'cuda:0', batch)
                    check(folder)
                    for name in ('candidates.json', 'train.parquet', 'validation.parquet', 'manifest.json'):
                        (folder / name).replace(OUT / name)
            else:
                check(OUT)
                from .mixed import MIXED, verify
                from ..utils.generation import TOKENIZER
                if (MIXED / 'manifest.json').is_file():
                    with SoftFileLock(str(MIXED / '.prepare.lock'), timeout=0):
                        meta = verify(MIXED, TOKENIZER)
                        print('混合数据通过校验：', meta['format'],
                              {key: info['rows'] for key, info in meta['splits'].items()})
    except Timeout:
        parser.error('已有蒸馏数据任务在运行')
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f'蒸馏数据检查失败：{error}\n')


if __name__ == '__main__':
    main()
