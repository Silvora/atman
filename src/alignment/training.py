"""在已有预训练权重上进行全参数监督微调。数据集已经将标签错位一次。"""

from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import json
import math

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from ..model import AtmanLM, ModelConfig
from ..pretraining.training import atomic_save, learning_rate, project_path, sha256_file
from ..run_directory import fresh_output_directory
from .data import SFTDataset, collate_batch


def output_directory(config):
    output = project_path(config["output_dir"])
    input_fields = ("base_checkpoint", "parent_checkpoint", "tokenizer", "data_dir",
                    "train_source", "validation_source", "target_source")
    resolved = output.resolve()
    for field in input_fields:
        if config.get(field) and project_path(config[field]).resolve().is_relative_to(resolved):
            raise ValueError(f"训练输出目录包含输入 {field}，请设置独立的 output_dir")
    return output


@contextmanager
def training_output(output, device, rank, world_size):
    # 主进程持有目录写锁，其他进程等待本次输出目录就绪。
    with fresh_output_directory(output) if rank == 0 else nullcontext():
        if world_size > 1:
            dist.barrier(device_ids=[device.index] if device.type == "cuda" else None)
        yield


def _validate_settings(config):
    for key in ("epochs", "batch_size", "log_interval"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed 必须为非负整数")
    for key in ("learning_rate", "weight_decay", "grad_clip", "warmup_ratio"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]):
            raise ValueError(f"{key} 必须为有限数")
    if config["learning_rate"] <= 0 or config["grad_clip"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("学习率和梯度裁剪须为正数，权重衰减须非负")
    if not 0 <= config["warmup_ratio"] <= 1:
        raise ValueError("warmup_ratio 须在 0 到 1 之间")
    marks = config["save_progress_percent"]
    if not isinstance(marks, list) or any(type(p) is not int or not 1 <= p <= 100 for p in marks):
        raise ValueError("save_progress_percent 应为 1 到 100 之间的整数列表")


def _loss_sum(model, inputs, labels, device, mixed_precision):
    inputs, labels = inputs.to(device), labels.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16) if mixed_precision else nullcontext():
        logits = model(inputs)
        return F.cross_entropy(
            logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum"
        )


@torch.inference_mode()
def _evaluate(model, data, batch_size, device, rank, world_size, mixed_precision):
    model.eval()
    loss_total = 0.0
    count = 0
    # 每个验证样本只分给一个进程，最后按实际参与监督的 token 数加权。
    for start in range(rank * batch_size, len(data), batch_size * world_size):
        inputs, labels = collate_batch([data[i] for i in range(start, min(start + batch_size, len(data)))])
        count += int(labels.ne(-100).sum())
        loss_total += _loss_sum(model, inputs, labels, device, mixed_precision).item()
    if world_size > 1:
        totals = torch.tensor([loss_total, count], dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        loss_total, count = totals.tolist()
    if not count or not math.isfinite(loss_total):
        raise RuntimeError("验证集没有助手目标 token，或验证损失出现 NaN/Inf")
    model.train()
    return loss_total / count, int(count)


def make_sft_optimizer(model, learning_rate, weight_decay):
    return torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": weight_decay},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ], lr=learning_rate, betas=(0.9, 0.95))


def _update(model, train_data, indices, optimizer, config, rate, device, rank, world_size, mixed_precision):
    # 全局批量大于单次显存预算时，分多次前反向传播再更新一次参数。
    per_gpu = config["batch_size"]
    stride = per_gpu * world_size
    batches = []
    count = 0
    for start in range(0, len(indices), stride):
        chunk = indices[start:start + stride]
        rows = [train_data[int(i)] for i in chunk[rank::world_size]]
        if rows:
            inputs, labels = collate_batch(rows)
            count += int(labels.ne(-100).sum())
        else:
            # 尾批的空进程也要调用 DDP。一个完全被屏蔽的目标贡献零梯度。
            inputs = torch.zeros((1, 1), dtype=torch.long)
            labels = torch.full_like(inputs, -100)
        batches.append((inputs, labels))

    if world_size > 1:
        target_count = torch.tensor(count, dtype=torch.long, device=device)
        dist.all_reduce(target_count)
        count = int(target_count)
    if count == 0:
        raise ValueError("训练批次中没有参与监督的助手 token")
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), dtype=torch.float32, device=device)
    for i, (inputs, labels) in enumerate(batches):
        sync = world_size == 1 or i + 1 == len(batches)
        with nullcontext() if sync else model.no_sync():
            loss = _loss_sum(model, inputs, labels, device, mixed_precision)
            # DDP 会除以进程数，还原后才是全部助手目标的平均梯度。
            (loss * (world_size / count)).backward()
        total += loss.detach()
    if world_size > 1:
        dist.all_reduce(total)
    if not torch.isfinite(total).item():
        raise RuntimeError("SFT 训练损失出现 NaN/Inf")
    torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return total.item(), count


def _save_best_from_latest(best_path, checkpoint):
    # 最佳检查点供推理或下游训练使用，仅保留模型和训练记录。
    best = {key: value for key, value in checkpoint.items() if key != "optimizer"}
    atomic_save(best_path, best)


def run(config: dict, device: torch.device, rank: int = 0, world_size: int = 1):
    """每次从配置的预训练权重初始化，按本次配置训练完整轮数。"""
    _validate_settings(config)
    output = output_directory(config)
    base = project_path(config["base_checkpoint"]).resolve()
    data_dir = project_path(config["data_dir"])
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少 SFT 数据缓存 {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tokenizer_hash = sha256_file(project_path(config["tokenizer"]))
    if manifest["tokenizer_sha256"] != tokenizer_hash:
        raise ValueError("SFT 缓存与当前分词器的 SHA-256 不一致")
    if config.get("max_seq_len", manifest["max_seq_len"]) != manifest["max_seq_len"]:
        raise ValueError("SFT 缓存的上下文长度与配置不同")
    train = SFTDataset(data_dir, "train")
    validation = SFTDataset(data_dir, "validation")
    if not len(train) or not len(validation):
        raise ValueError("SFT 训练集和验证集都需要至少一个样本")

    latest = output / "latest.pt"
    best_path = output / "best.pt"
    # 记录起始权重和训练数据的指纹，供后续阶段校验。
    identity = {
        "stage": "sft", "format_version": 1, "tokenizer_sha256": tokenizer_hash,
        "manifest_sha256": sha256_file(manifest_path), "base_sha256": sha256_file(base),
        "settings": {k: config[k] for k in ("epochs", "learning_rate", "weight_decay", "warmup_ratio", "grad_clip", "seed")},
    }
    state = torch.load(base, weights_only=True, map_location="cpu")
    if state.get("stage", "pretrain") != "pretrain":
        raise ValueError("通用 SFT 需要预训练基座权重")
    if state.get("tokenizer_sha256") != tokenizer_hash:
        raise ValueError("基座分词器指纹与 SFT 数据不一致")
    model_config = ModelConfig(**state["model_config"])
    if manifest["vocab_size"] != model_config.vocab_size:
        raise ValueError("SFT 缓存的词表大小与基座配置不一致")
    if manifest["max_seq_len"] > model_config.max_seq_len:
        raise ValueError(f"SFT 序列长度超过基座上下文上限 {model_config.max_seq_len}")

    global_batch = config["batch_size"] * world_size
    steps_per_epoch = math.ceil(len(train) / global_batch)
    total_steps = steps_per_epoch * config["epochs"]
    step, best_step, best_loss = 0, 0, math.inf
    if rank == 0:
        print(f"SFT {model_config.size.upper()} | 从 {base} 开始 | "
              f"训练 {len(train):,} 样本 | 验证 {len(validation):,} 样本 | "
              f"全局批量 {global_batch} | {device} × {world_size} | step {step}/{total_steps}", flush=True)
    torch.manual_seed(config["seed"])
    model = AtmanLM(model_config)
    model.load_state_dict(state["model"], strict=True)
    model.to(device)
    optimizer = make_sft_optimizer(model, config["learning_rate"], config["weight_decay"])
    del state
    wrapped = model
    if world_size > 1:
        wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                         broadcast_buffers=False)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    schedule = {**config, "min_learning_rate": config["learning_rate"] * 0.1}
    milestones = {(total_steps * p + 99) // 100 for p in config["save_progress_percent"]} | {total_steps}
    interval_loss, interval_tokens = 0.0, 0

    with training_output(output, device, rank, world_size):
        for epoch in range(config["epochs"]):
            order = np.random.default_rng(config["seed"] + epoch).permutation(len(train))
            for batch in range(steps_per_epoch):
                indices = order[batch * global_batch:(batch + 1) * global_batch]
                rate = learning_rate(step, total_steps, schedule)
                loss_sum, tokens = _update(wrapped, train, indices, optimizer, config, rate,
                                           device, rank, world_size, mixed_precision)
                step += 1
                interval_loss += loss_sum
                interval_tokens += tokens
                if step == 1 or step % config["log_interval"] == 0 or step in milestones:
                    if rank == 0:
                        print(f"epoch {epoch + 1}/{config['epochs']} | step {step}/{total_steps} "
                              f"({step / total_steps:.2%}) | loss={interval_loss / interval_tokens:.4f} "
                              f"| lr={rate:.3g} | 监督 token={interval_tokens:,}", flush=True)
                    interval_loss, interval_tokens = 0.0, 0
                if step in milestones:
                    value, val_tokens = _evaluate(model, validation, config["batch_size"], device,
                                                  rank, world_size, mixed_precision)
                    if value < best_loss:
                        best_step, best_loss = step, value
                    if rank == 0:
                        checkpoint = {
                            **identity, "model": model.state_dict(), "model_config": asdict(model_config),
                            "optimizer": optimizer.state_dict(), "global_batch_size": global_batch,
                            "step": step, "total_steps": total_steps, "best_step": best_step,
                            "validation_loss": value, "validation_tokens": val_tokens, "best_validation_loss": best_loss,
                        }
                        atomic_save(latest, checkpoint)
                        if step == best_step:
                            _save_best_from_latest(best_path, checkpoint)
                        print(f"验证 step={step} loss={value:.4f} token={val_tokens:,} "
                              f"| 最佳 step={best_step} loss={best_loss:.4f} | 已保存 {latest}", flush=True)
                    if world_size > 1:
                        dist.barrier()
    return {"step": step, "total_steps": total_steps, "best_validation_loss": best_loss}
