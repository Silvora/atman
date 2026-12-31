"""通用与专项监督微调及后训练共享的检查点管理。"""

from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import json
import math
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from ...model import AtmanLM, ModelConfig
from ...pretraining.training import atomic_save, learning_rate, project_path, sha256_file
from ...utils.run_directory import fresh_output_directory
from ..data import SFTDataset, collate_batch, load_targeted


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
    with fresh_output_directory(output) if rank == 0 else nullcontext(output) as run:
        if world_size > 1:
            dist.barrier(device_ids=[device.index] if device.type == "cuda" else None)
        yield run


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
    """从配置指定的权重重新初始化优化器，按本次配置训练完整轮数。"""
    _validate_settings(config)
    output = output_directory(config)
    initial = project_path(config["base_checkpoint"]).resolve()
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

    # 记录起始权重和训练数据的指纹，供后续阶段校验。
    identity = {
        "stage": "sft", "format_version": 1, "tokenizer_sha256": tokenizer_hash,
        "manifest_sha256": sha256_file(manifest_path), "base_sha256": sha256_file(initial),
        "settings": {k: config[k] for k in ("epochs", "learning_rate", "weight_decay", "warmup_ratio", "grad_clip", "seed")},
    }
    state = torch.load(initial, weights_only=True, map_location="cpu")
    if state.get("stage", "pretrain") != "pretrain":
        raise ValueError("通用 SFT 需要预训练基座权重")
    if state.get("tokenizer_sha256") != tokenizer_hash:
        raise ValueError("起始权重的分词器指纹与 SFT 数据不一致")
    model_config = ModelConfig(**state["model_config"])
    if manifest["vocab_size"] != model_config.vocab_size:
        raise ValueError("SFT 缓存的词表大小与基座配置不一致")
    if manifest["max_seq_len"] > model_config.max_seq_len:
        raise ValueError(f"SFT 序列长度超过基座上下文上限 {model_config.max_seq_len}")

    torch.manual_seed(config["seed"])
    model = AtmanLM(model_config)
    model.load_state_dict(state["model"], strict=True)
    del state
    return fit_supervised(config, device, rank, world_size, model=model, train=train, validation=validation,
                          identity=identity, initial=initial, output=output)


def fit_supervised(config, device, rank, world_size, *, model, train, validation, identity, initial, output,
                   dry_run=False, retention=None):
    """监督微调和离线动作蒸馏共用更新逻辑；由各阶段校验父权重、构建标签。"""
    model_config = model.config
    global_batch = config.get("global_batch_size", config["batch_size"] * world_size)
    if type(global_batch) is not int or global_batch < 1:
        raise ValueError("global_batch_size 必须为正整数")
    steps_per_epoch = math.ceil(len(train) / global_batch)
    total_steps = steps_per_epoch * config["epochs"]
    step, best_step, best_loss = 0, 0, math.inf
    if rank == 0:
        print(f"{identity['stage'].upper()} {model_config.size.upper()} | 从 {initial} 开始 | "
              f"训练 {len(train):,} 样本 | 验证 {len(validation):,} 样本 | "
              f"全局批量 {global_batch} | {device} × {world_size} | step {step}/{total_steps}", flush=True)
    model.to(device)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if dry_run:
        # 不创建优化器或输出目录，也不覆盖已有的检查点。
        for name, data in (("训练", train), ("验证", validation), ("对话保持", retention)):
            if data is None:
                continue
            preview = torch.utils.data.Subset(data, range(min(len(data), config["batch_size"] * world_size)))
            value, tokens = _evaluate(model, preview, config["batch_size"], device, rank, world_size, mixed_precision)
            if rank == 0:
                print(f"{name} dry-run 成功 | loss={value:.4f} | 监督 token={tokens:,}", flush=True)
        return
    optimizer = make_sft_optimizer(model, config["learning_rate"], config["weight_decay"])
    wrapped = model
    if world_size > 1:
        wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                         broadcast_buffers=False)
    schedule = {**config, "min_learning_rate": config["learning_rate"] * 0.1}
    milestones = {(total_steps * p + 99) // 100 for p in config["save_progress_percent"]} | {total_steps}
    interval_loss, interval_tokens = 0.0, 0

    with training_output(output, device, rank, world_size) as run:
        latest = run / "latest.pt"
        best_path = run / "best.pt"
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
                    metrics = {}
                    if retention is not None:
                        # 两类验证各占一半，不让较长的开放回答淹没工具决策，也不以测试题选权重。
                        replay, n = _evaluate(model, retention, config["batch_size"], device,
                                              rank, world_size, mixed_precision)
                        metrics = {"tool_loss": value, "retention_loss": replay, "retention_tokens": n}
                        if rank == 0:
                            print(f"工具 loss={value:.5f} | 对话保持 loss={replay:.5f}", flush=True)
                        value = (value + replay) / 2
                        val_tokens += n
                    if value < best_loss:
                        best_step, best_loss = step, value
                    if rank == 0:
                        checkpoint = {
                            **identity, **metrics, "model": model.state_dict(), "model_config": asdict(model_config),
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


# 专项监督微调

def _validate(config):
    for name in ("target_every", "global_batch_size", "batch_size", "log_interval"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} 须为正整数")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed 须为非负整数")
    for name in ("grad_clip", "learning_rate"):
        if not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f"{name} 须为正的有限数值")
    if not 0 <= config["warmup_ratio"] <= 1:
        raise ValueError("warmup_ratio 须介于 0 和 1 之间")
    marks = config["save_progress_percent"]
    if not isinstance(marks, list) or any(type(p) is not int or not 1 <= p <= 100 for p in marks):
        raise ValueError("save_progress_percent 应填写 1 到 100 之间的整数")


def training_steps(config, windows):
    """按专项窗口遍历次数计算混合训练步数，末批从下一遍补齐。"""
    modes = [name for name in ("epochs", "steps", "target_passes") if name in config]
    if len(modes) != 1:
        raise ValueError("请只设置 epochs 或 steps 中的一项，旧配置可用 target_passes 代替 epochs")
    mode = modes[0]
    for key in (mode, "target_every", "global_batch_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} 须为正整数")
    if mode == "steps":
        return config["steps"]
    batch_size = config["global_batch_size"]
    batches = (windows * config[mode] + batch_size - 1) // batch_size
    return batches * config["target_every"]


def _batches(length, batch_size, seed):
    """每遍按固定种子乱序，跨遍边界仍返回完整批次。"""
    if length < 1:
        raise ValueError("用于训练的数据集为空")
    epoch, offset = 0, 0
    pieces = []
    remaining = batch_size
    while True:
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(length)
        while offset < length:
            take = min(remaining, length - offset)
            pieces.append(order[offset:offset + take])
            offset += take
            remaining -= take
            if remaining == 0:
                yield pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
                pieces = []
                remaining = batch_size
        epoch += 1
        offset = 0


def run_targeted(config, device, rank=0, world_size=1, *, from_pretrain=False, dry_run=False):
    _validate(config)
    parent = project_path(config["parent_checkpoint"]).resolve()
    output = output_directory(config)
    data_dir = project_path(config["data_dir"])
    tokenizer = project_path(config["tokenizer"])
    source = project_path(config["target_source"])
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    identity = {
        "stage": "targeted_sft", "format_version": 1, "parent_sha256": sha256_file(parent),
        "manifest_sha256": sha256_file(manifest_path), "tokenizer_sha256": sha256_file(tokenizer),
        "target_sha256": sha256_file(source),
        "settings": {k: config[k] for k in ("model_size", "global_batch_size", "target_every",
                                             "seed", "learning_rate", "warmup_ratio", "grad_clip")},
    }
    if from_pretrain:
        identity["training_profile"] = "full_sft"
    if manifest["tokenizer_sha256"] != identity["tokenizer_sha256"]:
        raise ValueError("通用数据缓存与当前词表的指纹不符")
    state = torch.load(parent, weights_only=True, mmap=True, map_location="cpu")
    parent_stage = state.get("stage", "pretrain")
    allowed_stages = ("pretrain",) if from_pretrain else ("sft", "targeted_sft")
    if parent_stage not in allowed_stages or "model" not in state:
        raise ValueError(f"SFT 起始权重阶段 {parent_stage} 不匹配，配置需要 {', '.join(allowed_stages)}")
    if state.get("tokenizer_sha256") != identity["tokenizer_sha256"]:
        raise ValueError("检查点与当前词表不匹配")
    model_config = ModelConfig(**state["model_config"])
    if model_config.size != config["model_size"] or model_config.vocab_size != manifest["vocab_size"]:
        raise ValueError("配置的模型规格或缓存词表大小与检查点不同")
    if manifest["max_seq_len"] > model_config.max_seq_len:
        raise ValueError("通用数据缓存的序列长度超出了模型上下文")

    target = load_targeted(source, tokenizer, model_config.max_seq_len, data_dir.parent / "sft_targeted")
    total = training_steps(config, len(target))
    identity["settings"]["steps"] = total
    epochs = config.get("epochs", config.get("target_passes"))
    if epochs is not None:
        identity["settings"]["epochs"] = epochs
    # 新一轮专项训练可加载旧权重，同时分别记录父模型与当前回放数据的来源。
    identity["parent_manifest_sha256"] = state.get("manifest_sha256")
    # step 记录本次更新数，parent_step 记录直接父检查点的步数。
    parent_step = state["step"]
    best_step, best_loss = 0, math.inf
    phase = "SFT" if from_pretrain else "专项 SFT"
    if rank == 0:
        print(f"SFT 父权重 {parent} | 输出目录 {output}",
              flush=True)
        print(f"{phase} {model_config.size.upper()} | 父检查点 step {parent_step} | "
              f"step 0/{total} | 全局批量 {config['global_batch_size']} | {device} × {world_size}", flush=True)
    original = SFTDataset(data_dir, "train")
    validation = SFTDataset(data_dir, "validation")
    every, batch = config["target_every"], config["global_batch_size"]
    if not len(original) or not len(validation) or not len(target):
        raise ValueError("通用训练、验证和专项数据集都需要至少一个样本")
    original_order = _batches(len(original), batch, config["seed"])
    target_order = _batches(len(target), batch, config["seed"] + 1)

    model = AtmanLM(model_config)
    model.load_state_dict(state["model"])
    model.to(device)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if dry_run:
        for name, data in (("通用", original), ("专项", target)):
            preview = torch.utils.data.Subset(data, range(min(len(data), 8)))
            value, tokens = _evaluate(model, preview, config["batch_size"], device, rank, world_size, mixed_precision)
            if rank == 0:
                print(f"{name} dry-run 成功 | loss={value:.4f} | 监督 token={tokens:,}", flush=True)
        return
    # 每次专项微调都新建 AdamW，只从父检查点加载模型权重。
    weight_decay = config.get("weight_decay", state.get("settings", {}).get("weight_decay", 0.01))
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay 须为非负有限数")
    optimizer = make_sft_optimizer(model, config["learning_rate"], weight_decay)
    identity["settings"]["weight_decay"] = weight_decay
    model_spec = state["model_config"]
    del state
    wrapped = model
    if world_size > 1:
        wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                         broadcast_buffers=False)
    schedule = {**config, "min_learning_rate": config["learning_rate"] * 0.1}
    milestones = {(total * p + 99) // 100 for p in config["save_progress_percent"]} | {total}
    if rank == 0:
        print(f"通用训练窗口 {len(original):,} | 专项窗口 {len(target):,} | "
              f"每 {every} 步中 1 步专项 | 通用验证窗口 {len(validation):,}", flush=True)
    # 通用对话和短答标签数相差很大，分别记录按监督 token 加权的平均训练损失。
    interval_start = time.monotonic()
    interval_steps = 0
    losses = [0.0, 0.0]
    counts = [0, 0]
    with training_output(output, device, rank, world_size) as run_output:
        latest, best_path = run_output / "latest.pt", run_output / "best.pt"
        for step in range(1, total + 1):
            use_target = step % every == 0
            data, indices = (target, next(target_order)) if use_target else (original, next(original_order))
            rate = learning_rate(step - 1, total, schedule)
            loss, tokens = _update(wrapped, data, indices, optimizer, config, rate, device, rank, world_size, mixed_precision)
            losses[use_target] += loss
            counts[use_target] += tokens
            interval_steps += 1
            if step == 1 or step % config["log_interval"] == 0 or step in milestones:
                if rank == 0:
                    details = " | ".join(f"{label} loss={loss_sum / count:.4f}"
                                         for label, loss_sum, count in zip(("通用", "专项"), losses, counts) if count)
                    speed = interval_steps / (time.monotonic() - interval_start)
                    print(f"{phase} step {step}/{total} ({step / total:.1%}) | {details} | lr={rate:.3g} | "
                          f"{speed:.2f} step/s", flush=True)
                losses, counts = [0.0, 0.0], [0, 0]
                interval_steps = 0
                interval_start = time.monotonic()
            if step in milestones:
                started = time.monotonic()
                value, val_tokens = _evaluate(model, validation, config["batch_size"], device, rank, world_size, mixed_precision)
                evaluated = time.monotonic()
                if value < best_loss:
                    best_step, best_loss = step, value
                if rank == 0:
                    snapshot = {**identity, "model_config": model_spec, "model": model.state_dict(),
                                "optimizer": optimizer.state_dict(), "global_batch_size": batch,
                                "parent_step": parent_step, "step": step, "total_steps": total,
                                "best_step": best_step, "best_validation_loss": best_loss,
                                "validation_loss": value, "validation_tokens": val_tokens}
                    atomic_save(latest, snapshot)
                    if best_step == step:
                        _save_best_from_latest(best_path, snapshot)
                    print(f"通用验证 step={step} loss={value:.4f} token={val_tokens:,} 用时 {evaluated-started:.1f} 秒 | "
                          f"最佳 step={best_step} | 已保存 {latest}，写盘 {time.monotonic()-evaluated:.1f} 秒", flush=True)
                if world_size > 1:
                    dist.barrier()
                interval_start = time.monotonic()
    return {"step": step, "total_steps": total, "best_validation_loss": best_loss}
