"""从对应 RL 权重混合学习工具动作与对话，不加载教师或在线生成答案。"""

import argparse
import hashlib
import os
from pathlib import Path

from filelock import SoftFileLock, Timeout
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist

from ..alignment.data import IGNORE, load_sft_tokenizer
from ..alignment.sft.training import _validate_settings, fit_supervised, output_directory
from ..model import AtmanLM, ModelConfig
from ..pretraining.training import project_path, sha256_file
from ..utils.generation import encode_history
from ..utils.run_directory import check_directory
from ..utils.training_config import DISTILL_CONFIG, load_config
from .verify import check
from .mixed import PARTS, valid_turns, verify


def encode_split(path, summary, tokenizer, ids):
    """保留完整历史，只监督最后一轮回答（或工具动作）及其结束符。"""
    # 校验和解析同一份内存快照，不生成额外的磁盘缓存。
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != summary['sha256']:
        raise ValueError(f'{path} 与已验收的蒸馏数据不一致')
    messages = pq.read_table(pa.BufferReader(raw), columns=['messages'])['messages']
    if not len(messages) or len(messages) != summary['rows']:
        raise ValueError(f'{path} 决策数不符或为空')
    samples = []
    for row in messages:
        turns = row.as_py()
        if not valid_turns(turns):
            raise ValueError('角色顺序错误或包含特殊标记')
        prompt = encode_history(turns[:-1], tokenizer, ids)
        answer = tokenizer.encode(turns[-1]['content'], add_special_tokens=False).ids + [ids['<|end|>']]
        if len(prompt) > 384 or not 2 <= len(answer) <= 128:
            raise ValueError('决策超出 /auto 的输入或生成预算')
        inputs = torch.tensor(prompt + answer[:-1], dtype=torch.long)
        labels = torch.tensor([IGNORE] * (len(prompt) - 1) + answer, dtype=torch.long)
        samples.append((inputs, labels))
    return samples


def load_data(config, rank, world_size):
    folder = project_path(config['data_dir'])
    tokenizer_path = project_path(config['tokenizer'])
    if not (folder / 'manifest.json').is_file():
        raise FileNotFoundError('缺少蒸馏数据，请先执行 bash scripts/distill.sh mix')
    # 整个队列只回放一次；其余进程据同一清单核对实际读取的分区，不能自行重划验证集。
    verified = [None]
    if rank == 0:
        print('正在复核蒸馏数据、评测排除清单和分区…', flush=True)
        with SoftFileLock(str(folder / '.prepare.lock'), timeout=0):
            meta = (verify if folder.name == 'distill_mixed' else check)(folder, tokenizer_path)
            verified[0] = (meta, sha256_file(folder / 'manifest.json'))
    if world_size > 1:
        dist.broadcast_object_list(verified, src=0)
    meta, fingerprint = verified[0]
    if sha256_file(tokenizer_path) != meta['tokenizer_sha256']:
        raise ValueError('蒸馏数据和分词器不匹配')
    tokenizer, ids = load_sft_tokenizer(tokenizer_path)
    splits = {name: encode_split(folder / f'{name}.parquet', meta['splits'][name], tokenizer, ids)
              for name in (PARTS if meta.get('format') in ('mixed-v1', 'mixed-v2') else ('train', 'validation'))}
    provenance = {
        'teacher': meta['teacher'], 'manifest_sha256': fingerprint,
        'tokenizer_sha256': meta['tokenizer_sha256'],
        'splits_sha256': {name: meta['splits'][name]['sha256'] for name in splits},
        'data_format': meta.get('format', 'actions'),
    }
    return splits, provenance, tokenizer.get_vocab_size()


def train(config, data, device, rank=0, world_size=1, *, dry_run=False):
    splits, provenance, vocab_size = data
    _validate_settings(config)
    output = output_directory(config)
    check_directory(output)
    parent = project_path(config['parent_checkpoint']).resolve()
    state = torch.load(parent, map_location='cpu', weights_only=True, mmap=True)
    if state.get('stage') != 'rl':
        raise ValueError('工具蒸馏需要对应模型的 RL 检查点')
    if state.get('tokenizer_sha256') != provenance['tokenizer_sha256']:
        raise ValueError('RL 检查点与蒸馏数据的分词器不匹配')
    spec = ModelConfig(**state['model_config'])
    if spec.size != config['model_size'] or spec.vocab_size != vocab_size:
        raise ValueError('RL 检查点的模型规格或词表大小不匹配')
    if any(len(x) > spec.max_seq_len for rows in splits.values() for x, _ in rows):
        raise ValueError('工具决策超过学生模型上下文，不能截掉提示或目标')

    identity = {
        **provenance, 'stage': 'distill', 'format_version': 1, 'parent_step': state['step'],
        'parent_sha256': sha256_file(parent),
        'settings': {k: config[k] for k in ('model_size', 'epochs', 'global_batch_size', 'batch_size',
                                             'learning_rate', 'weight_decay', 'warmup_ratio', 'grad_clip', 'seed')},
    }
    torch.manual_seed(config['seed'])
    model = AtmanLM(spec)
    model.load_state_dict(state['model'], strict=True)
    del state
    return fit_supervised(config, device, rank, world_size, model=model, **splits, identity=identity,
                          initial=parent, output=output, dry_run=dry_run)


def queue(path, profile):
    configs = []
    for size in (('s', 'm') if profile == 'both' else (profile,)):
        config = load_config(path, size)
        if config['model_size'] != size:
            raise ValueError(f'配置与请求的规格 {size} 不符')
        if not project_path(config['parent_checkpoint']).is_file():
            raise FileNotFoundError(f"找不到 RL 权重：{config['parent_checkpoint']}")
        # 防止误把新权重写到任何一个已有的 RL、SFT 或预训练目录。
        if output_directory(config).resolve().name != f'distill_{size}':
            raise ValueError(f'蒸馏输出目录应独立命名为 distill_{size}')
        if configs and any(config[k] != configs[0][k] for k in ('data_dir', 'tokenizer')):
            raise ValueError('both 需共用蒸馏数据和分词器')
        configs.append(config)
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DISTILL_CONFIG)
    parser.add_argument('--model', choices=('s', 'm', 'both'), required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu', 'mps'), required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device(args.device)
    try:
        configs = queue(project_path(args.config), args.model)
        if device.type == 'cuda':
            if not torch.cuda.is_available() or torch.cuda.device_count() < world:
                parser.error('所选 CUDA 设备不可用，请检查编号和 PyTorch 环境')
            device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
            torch.cuda.set_device(device)
        elif device.type == 'mps':
            if world != 1 or not torch.backends.mps.is_available():
                parser.error('MPS 需要可用的单进程 Apple GPU 环境')
        else:
            torch.set_num_threads(min(4, torch.get_num_threads()))
        if world > 1:
            dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
        data = load_data(configs[0], rank, world)
        for config in configs:
            train(config, data, device, rank, world, dry_run=args.dry_run)
        if rank == 0:
            print('蒸馏前向检查完成，未更新权重。' if args.dry_run else '蒸馏训练已完成。', flush=True)
    except Timeout:
        parser.exit(1, '蒸馏数据正在生成或复核，请稍后再试。\n')
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f'蒸馏失败：{error}\n')
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
