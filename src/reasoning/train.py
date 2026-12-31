"""从已对齐权重开始，用在线采样和可验证答案做组相对策略更新。"""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from ..alignment.data import load_sft_tokenizer
from ..utils.generation import encode_history
from ..alignment.sft.training import _save_best_from_latest, _validate_settings, output_directory, training_output
from ..model import AtmanLM, ModelConfig
from ..pretraining.training import atomic_save, learning_rate, project_path, sha256_file
from ..utils.training_config import RL_CONFIG, load_config
from .data import FORMAT
from .rewards import score
from .sources import TASKS


@torch.inference_mode()
def generate(model, prompts, ids, limit, device, amp, *, temperature=None, generator=None):
    """按每条前缀的有效位置生成，保留首个结束标记供策略更新。"""
    width = max(map(len, prompts))
    batch = len(prompts)
    tokens = torch.full((batch, width + limit), ids["<|pad|>"], device=device)
    lengths = torch.tensor([len(prompt) for prompt in prompts], device=device)
    for row, prompt in enumerate(prompts):
        tokens[row, :len(prompt)] = torch.as_tensor(prompt, device=device)
    rows = torch.arange(batch, device=device)
    active = torch.ones(batch, dtype=torch.bool, device=device)
    ends = (ids["<|end|>"], ids["<|eos|>"])
    predicted = []
    for step in range(limit):
        with amp():
            logits = model.next_token_logits(tokens[:, :width + step], lengths - 1).float()
        if temperature is None:
            next_ids = logits.argmax(dim=-1)
        else:
            probabilities = (logits / temperature).softmax(dim=-1)
            next_ids = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
        tokens[rows, lengths] = next_ids
        lengths += 1
        predicted.append(next_ids)
        active &= next_ids.ne(ends[0]) & next_ids.ne(ends[1])
        if not active.any().item():
            break
    results = []
    for row in torch.stack(predicted, dim=1).tolist():
        stop = next((index for index, token in enumerate(row) if token in ends), len(row))
        stopped = stop < len(row)
        results.append((row[:stop + stopped], stopped))
    return results


def policy_loss(policy, reference, prompt, completions, rewards, config, device, amp):
    """一批在线样本只更新一次，使用组内相对奖励和固定参考模型的 KL 约束。"""
    replies = [tokens for tokens, _ in completions]
    sequences = [prompt + reply for reply in replies]
    width = max(map(len, sequences)) - 1
    inputs = torch.zeros((len(replies), width), dtype=torch.long, device=device)
    labels = torch.full_like(inputs, -100)
    for row, (sequence, reply) in enumerate(zip(sequences, replies, strict=True)):
        inputs[row, :len(sequence) - 1] = torch.as_tensor(sequence[:-1], device=device)
        labels[row, len(prompt) - 1:len(sequence) - 1] = torch.as_tensor(reply, device=device)
    mask = labels.ne(-100)
    scores = torch.tensor(rewards, device=device)
    advantages = (scores - scores.mean()) / scores.std(unbiased=False).clamp_min(1e-6)
    with amp():
        logits = policy(inputs)[mask].float() / config["temperature"]
        with torch.no_grad():
            ref_logits = reference(inputs)[mask].float() / config["temperature"]
    log_probs = logits.log_softmax(dim=-1)
    ref_log_probs = ref_logits.log_softmax(dim=-1)
    selected = log_probs.gather(1, labels[mask].unsqueeze(1)).squeeze(1)
    advantage = advantages[:, None].expand_as(labels)[mask]
    weight = mask.sum(dim=1).reciprocal()[:, None].expand_as(labels)[mask] / len(replies)
    kl = (log_probs.exp() * (log_probs - ref_log_probs)).sum(dim=-1)
    return (weight * (-advantage * selected + config["kl_beta"] * kl)).sum()


def load_data(config, tokenizer, ids, limit, fingerprint):
    directory = project_path(config["data_dir"])
    if not (directory / "manifest.json").is_file():
        raise FileNotFoundError(f"找不到 RL 数据 {directory}，请运行 bash scripts/rl.sh prepare")
    with FileLock(str(directory) + ".lock"):
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != FORMAT:
            raise ValueError("需要多任务 RL 数据，请执行 bash scripts/rl.sh prepare")
        if manifest["tokenizer_sha256"] != fingerprint:
            raise ValueError("RL 数据与当前分词器的指纹不符，请重新准备")
        datasets, groups = {}, set()
        for split in ("train", "validation"):
            path = directory / f"{split}.parquet"
            if sha256_file(path) != manifest["splits_sha256"][split]:
                raise ValueError(f"{path} 与清单的指纹不一致")
            items = []
            split_groups = set()
            for row in pq.read_table(path).to_pylist():
                prompt = encode_history(row["messages"], tokenizer, ids)
                answer = row["answer"]
                answer_ids = tokenizer.encode(answer, add_special_tokens=False).ids
                if row["task"] not in TASKS or not answer_ids:
                    raise ValueError(f"任务或答案无效 {row['source_ref']}")
                if len(prompt) > limit or len(answer_ids) + 1 > config["max_new_tokens"]:
                    raise ValueError(f"样本超出上下文或回答预算 {row['source_ref']}")
                if row["group"] in groups:
                    raise ValueError(f"训练与验证材料重复 {row['source_ref']}")
                split_groups.add(row["group"])
                items.append((prompt, (row["task"], answer)))
            if not items or len(items) != manifest["counts"][split]:
                raise ValueError(f"{path} 样本数与清单不符或分区为空")
            groups.update(split_groups)
            datasets[split] = items
    return datasets, manifest["splits_sha256"]


def validation_sample(holdout, count, seed):
    """固定分层抽样，各任务轮流取题。未抽出的验证题留作复测。"""
    groups = {task: [] for task in TASKS}
    for item in holdout:
        groups[item[1][0]].append(item)
    rng = np.random.default_rng(seed)
    for items in groups.values():
        rng.shuffle(items)
    sample = []
    while len(sample) < min(count, len(holdout)):
        for items in groups.values():
            if items and len(sample) < count:
                sample.append(items.pop())
    return sample


def validate(model, dataset, tokenizer, ids, config, device, rank, world, amp):
    local = dataset[rank::world]
    counts = {task: [0, 0, 0, 0] for task in TASKS}
    for start in range(0, len(local), config["batch_size"]):
        batch = local[start:start + config["batch_size"]]
        completions = generate(model, [row[0] for row in batch], ids, config["max_new_tokens"], device, amp)
        for result, (_, expected) in zip(completions, batch, strict=True):
            _, correct, stopped = score(result, tokenizer, expected)
            row = counts[expected[0]]
            row[0] += correct and stopped
            row[1] += correct
            row[2] += stopped
            row[3] += 1
    totals = torch.tensor(list(counts.values()), device=device)
    if world > 1:
        dist.all_reduce(totals)
    keys = ("exact_and_stopped", "exact", "stopped", "total")
    metrics = dict(zip(keys, totals.sum(0).tolist()))
    metrics["by_task"] = {task: dict(zip(keys, row)) for task, row in zip(TASKS, totals.tolist())}
    return metrics


def update(policy, wrapped, reference, rows, tokenizer, ids, config, optimizer,
           device, rank, world, amp, generator):
    stats = torch.zeros(3, device=device)
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(rows), world):
        index = start + rank
        real = index < len(rows)
        prompt, expected = rows[index if real else start]
        samples = generate(policy, [prompt] * config["group_size"], ids, config["max_new_tokens"], device, amp,
                           temperature=config["temperature"], generator=generator)
        rewards = [score(result, tokenizer, expected)[0] for result in samples]
        if real:
            stats += stats.new_tensor([sum(rewards) / len(rewards), min(rewards) != max(rewards), max(rewards)])
        sync = world == 1 or start + world >= len(rows)
        with nullcontext() if sync else wrapped.no_sync():
            loss = policy_loss(wrapped, reference, prompt, samples, rewards, config, device, amp)
            (loss * (world / len(rows) if real else 0)).backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), config["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    if world > 1:
        dist.all_reduce(stats)
    return (stats / len(rows)).tolist()


def train(config, device, rank, world, dry_run=False):
    _validate_settings(config)
    for name in ("group_size", "global_batch_size", "max_new_tokens", "validation_samples"):
        minimum = 2 if name == "group_size" else 1
        if type(config[name]) is not int or config[name] < minimum:
            raise ValueError(f"{name} 须为不小于 {minimum} 的整数")
    if "max_steps" in config and (type(config["max_steps"]) is not int or config["max_steps"] < 1):
        raise ValueError("max_steps 须为正整数")
    for name in ("temperature", "kl_beta"):
        if not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f"{name} 须为有限正数")
    parent = project_path(config["parent_checkpoint"])
    if not parent.is_file():
        raise FileNotFoundError(f"找不到强化学习起始权重 {parent}")
    output = output_directory(config)
    tokenizer_path = project_path(config["tokenizer"])
    fingerprint = sha256_file(tokenizer_path)
    tokenizer, ids = load_sft_tokenizer(tokenizer_path)
    checkpoint = torch.load(parent, weights_only=True, mmap=True, map_location="cpu")
    spec = ModelConfig(**checkpoint["model_config"])
    parent_stage = checkpoint.get("stage")
    if (parent_stage not in ("sft", "targeted_sft", "dpo") or checkpoint["tokenizer_sha256"] != fingerprint
            or spec.size != config["model_size"] or spec.vocab_size != tokenizer.get_vocab_size()):
        raise ValueError("强化学习起始权重须为同规格、同分词器的 SFT 或 DPO 检查点")
    limit = spec.max_seq_len - config["max_new_tokens"] + 1
    datasets, hashes = load_data(config, tokenizer, ids, limit, fingerprint)
    rows, holdout = datasets["train"], datasets["validation"]
    holdout = validation_sample(holdout, config["validation_samples"], config["seed"])
    batch_size = config["global_batch_size"]
    batches = math.ceil(len(rows) / batch_size)
    total = batches * config["epochs"]
    total = min(config.get("max_steps", total), total)
    policy = AtmanLM(spec)
    policy.load_state_dict(checkpoint["model"])
    policy.to(device)
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if mixed else nullcontext
    generator = None
    torch.manual_seed(config["seed"] + rank)
    if device.type in ("cpu", "cuda"):
        generator = torch.Generator(device=device).manual_seed(config["seed"] + rank)
    if rank == 0:
        print(f"RL {spec.size.upper()} | 起始权重 {parent} ({parent_stage}, step {checkpoint['step']}) | "
              f"训练题 {len(rows):,} | "
              f"验证题 {len(holdout):,} | 优化步 {total:,} | {device} × {world}", flush=True)
    if dry_run:
        subset = holdout[:max(len(TASKS), world * config["batch_size"])]
        results = validate(policy, subset, tokenizer, ids, config, device, rank, world, amp)
        prompt, expected = rows[rank % len(rows)]
        samples = generate(policy, [prompt] * config["group_size"], ids, config["max_new_tokens"], device, amp,
                           temperature=config["temperature"], generator=generator)
        rewards = [score(result, tokenizer, expected)[0] for result in samples]
        loss = policy_loss(policy, policy, prompt, samples, rewards, config, device, amp)
        if not torch.isfinite(loss).item():
            raise ValueError("dry-run 目标函数出现 NaN/Inf")
        if rank == 0:
            print(f"dry-run 成功 | 验证 {results} | 采样奖励 {rewards} | loss={loss.item():.4f}", flush=True)
        return

    reference = AtmanLM(spec)
    reference.load_state_dict(checkpoint["model"])
    reference.requires_grad_(False).eval().to(device)
    wrapped = policy if world == 1 else DistributedDataParallel(
        policy, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    identity = {"stage": "rl", "format_version": 1, "parent_step": checkpoint["step"],
                "parent_sha256": sha256_file(parent), "model_config": vars(spec),
                "tokenizer_sha256": fingerprint, "splits_sha256": hashes, "settings": config}
    del checkpoint
    marks = {math.ceil(total * mark / 100) for mark in config["save_progress_percent"]} | {total}
    schedule = {**config, "min_learning_rate": config["learning_rate"] * 0.1}
    baseline = validate(policy, holdout, tokenizer, ids, config, device, rank, world, amp)
    if rank == 0:
        print(f"起始模型基线 {baseline}", flush=True)
    best_score, best_step = (-1, -1), 0
    with training_output(output, device, rank, world) as run_output:
        window = np.zeros(3)
        examples = 0
        for step in range(1, total + 1):
            epoch, batch = divmod(step - 1, batches)
            if batch == 0:
                order = np.random.default_rng(config["seed"] + epoch).permutation(len(rows))
            chosen = [rows[i] for i in order[batch * batch_size:(batch + 1) * batch_size]]
            rate = learning_rate(step - 1, total, schedule)
            for group in optimizer.param_groups:
                group["lr"] = rate
            stats = update(policy, wrapped, reference, chosen, tokenizer, ids, config, optimizer,
                           device, rank, world, amp, generator)
            if rank == 0:
                window += np.asarray(stats) * len(chosen)
                examples += len(chosen)
            if rank == 0 and (step == 1 or step % config["log_interval"] == 0 or step in marks):
                reward, varied, solved = window / examples
                window.fill(0)
                examples = 0
                print(f"RL step {step}/{total} ({step / total:.1%}) | 奖励 {reward:.4f} | "
                      f"非同分组 {varied:.1%} | 组内至少一次正确并结束 {solved:.1%} | lr={rate:.3g}", flush=True)
            if step in marks:
                metrics = validate(policy, holdout, tokenizer, ids, config, device, rank, world, amp)
                value = (metrics["exact_and_stopped"], metrics["exact"])
                if value > best_score:
                    best_score, best_step = value, step
                if rank == 0:
                    snapshot = {**identity, "model": policy.state_dict(), "optimizer": optimizer.state_dict(),
                                "step": step, "total_steps": total, "best_step": best_step,
                                "validation_metrics": metrics, "parent_validation_metrics": baseline}
                    atomic_save(run_output / "latest.pt", snapshot)
                    if step == best_step:
                        _save_best_from_latest(run_output / "best.pt", snapshot)
                    print(f"验证 step {step} | {metrics} | 最佳 step {best_step}", flush=True)
                if world > 1:
                    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=RL_CONFIG)
    parser.add_argument("--model", choices=("s", "m"), default="m")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    try:
        config = load_config(project_path(args.config), args.model)
        device = torch.device(args.device)
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
            torch.cuda.set_device(device)
        if device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        if world > 1:
            if args.device == "mps":
                parser.error("MPS 仅支持单进程")
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        train(config, device, rank, world, args.dry_run)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"错误：{error}\n")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
