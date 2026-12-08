"""从通用 SFT 的权重初始化，在独立目录进行专项微调。"""
import json
import math
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ..model import AtmanLM, ModelConfig
from ..pretraining.training import atomic_save, learning_rate, project_path, sha256_file
from .data import SFTDataset
from .targeted_data import load_targeted
from .training import _evaluate, _save_best_from_latest, _update, make_sft_optimizer, output_directory, training_output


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
    """专项批次按固定种子遍历窗口，末批不足时从下一遍补齐。"""
    if ("steps" in config) == ("target_passes" in config):
        raise ValueError("请在 steps 和 target_passes 中选择一项")
    mode = "steps" if "steps" in config else "target_passes"
    for key in (mode, "target_every", "global_batch_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} 须为正整数")
    if mode == "steps":
        return config["steps"]
    batch_size = config["global_batch_size"]
    batches = (windows * config["target_passes"] + batch_size - 1) // batch_size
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


def run(config, device, rank=0, world_size=1):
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
    if manifest["tokenizer_sha256"] != identity["tokenizer_sha256"]:
        raise ValueError("通用数据缓存与当前词表的指纹不符")
    latest, best_path = output / "latest.pt", output / "best.pt"
    state = torch.load(parent, weights_only=True, mmap=True, map_location="cpu")
    if state.get("stage") != "sft" or "model" not in state:
        raise ValueError("专项训练需要配置指定的通用 SFT 模型权重")
    if any(state.get(k) != identity[k] for k in ("manifest_sha256", "tokenizer_sha256")):
        raise ValueError("检查点与通用数据缓存或词表不匹配")
    model_config = ModelConfig(**state["model_config"])
    if model_config.size != config["model_size"] or model_config.vocab_size != manifest["vocab_size"]:
        raise ValueError("配置的模型规格或缓存词表大小与检查点不同")
    if manifest["max_seq_len"] > model_config.max_seq_len:
        raise ValueError("通用数据缓存的序列长度超出了模型上下文")

    target = load_targeted(source, tokenizer, model_config.max_seq_len, data_dir.parent / "sft_targeted")
    total = training_steps(config, len(target))
    identity["settings"]["steps"] = total
    if "target_passes" in config:
        identity["settings"]["target_passes"] = config["target_passes"]
    # step 单独记录专项的更新数；parent_step 始终是起始通用 SFT 的训练步数。
    parent_step = state["step"]
    best_step, best_loss = 0, math.inf
    if rank == 0:
        print(f"通用 SFT 父权重 {parent} | 输出目录 {output}",
              flush=True)
        print(f"专项 SFT {model_config.size.upper()} | 父检查点 step {parent_step} | "
              f"专项 step 0/{total} | 全局批量 {config['global_batch_size']} | {device} × {world_size}", flush=True)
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
    # 两个 SFT 阶段各自从零初始化 AdamW；父权重只决定模型的起点。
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
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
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
    with training_output(output, device, rank, world_size):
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
                    print(f"专项 step {step}/{total} ({step / total:.1%}) | {details} | lr={rate:.3g} | "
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
