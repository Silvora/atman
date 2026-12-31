"""用同一提示下的优选/劣选回复做 DPO，参考模型固定在起始 SFT 权重。"""

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from ...model import AtmanLM, ModelConfig
from ...pretraining.training import atomic_save, learning_rate, project_path, sha256_file
from ...utils.training_config import DPO_CONFIG, load_config
from ..data import collate_batch, load_sft_tokenizer, preference_identity
from ...utils.generation import encode_history
from .verified import TARGETS
from ..sft.training import _save_best_from_latest, _validate_settings, output_directory, training_output


def category_weights(categories):
    """在全量样本上调整训练损失。少数类单对权重最多为平均值的三倍。"""
    if not any(categories):
        return np.ones(len(categories), dtype=np.float32)
    counts = Counter(categories)
    if counts.keys() - TARGETS.keys():
        raise ValueError("偏好数据包含未知类别或缺少类别")
    remaining, active, weights = len(categories), set(counts), {}
    while active:
        budget = sum(TARGETS[name] for name in active)
        proposed = {name: remaining * TARGETS[name] / (budget * counts[name]) for name in active}
        capped = {name for name, weight in proposed.items() if weight > 3}
        if not capped:
            weights.update(proposed)
            break
        for name in capped:
            weights[name] = 3
            remaining -= 3 * counts[name]
        active -= capped
    return np.asarray([weights[name] for name in categories], dtype=np.float32)


def load_pairs(path, tokenizer, ids, max_seq_len, categories=None):
    """完整保留两条回复和共同提示。截断可能丢掉两条回复的分歧所在。"""
    pairs, prompts, counts = [], set(), Counter()
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                messages, chosen, rejected = row["messages"], row["chosen"], row["rejected"]
                if (not isinstance(messages, list) or not messages or
                    any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
                        or not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages)
                    or messages[-1]["role"] != "user" or
                    any(not isinstance(x, str) or not x.strip() for x in (chosen, rejected))):
                    raise ValueError("无效的对话前缀或偏好回复")
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{number} 偏好数据格式错误") from error

            key = preference_identity(messages, chosen, rejected)
            if key[1] == key[2]:
                counts["identical"] += 1
                continue
            if key in seen:
                counts["duplicate"] += 1
                continue
            prefix = encode_history(messages, tokenizer, ids)
            answers = [encoding.ids + [ids["<|end|>"]] for encoding in
                       tokenizer.encode_batch([chosen, rejected], add_special_tokens=False)]
            if answers[0] == answers[1]:
                counts["identical"] += 1
                continue
            # 输入为完整序列去掉最后一个 token，最后一个 end 作为训练目标。
            if len(prefix) + max(map(len, answers)) - 1 > max_seq_len:
                counts["overlength"] += 1
                continue
            prefix = np.asarray(prefix, dtype="<u2")
            seen.add(key)
            prompts.add(hashlib.sha256(prefix.tobytes()).digest())
            if categories is not None:
                categories.append(row.get("category"))
            pairs.append((prefix, *(np.asarray(answer, dtype="<u2") for answer in answers)))
    if not pairs:
        raise ValueError(f"{path} 没有能完整放入 {max_seq_len} 上下文的有效偏好对，过滤统计 {dict(counts)}")
    return pairs, prompts, counts


def pair_batch(rows):
    """前半批是 chosen，后半批是 rejected，同一行对的提示和位置编码一致。"""
    samples = []
    for branch in (1, 2):
        for row in rows:
            prefix = row[0]
            sequence = torch.from_numpy(np.concatenate((prefix, row[branch])).astype(np.int64))
            labels = sequence[1:].clone()
            labels[:len(prefix) - 1] = -100
            samples.append((sequence[:-1], labels))
    return collate_batch(samples)


def completion_logps(model, inputs, labels, mixed):
    with torch.autocast("cuda", dtype=torch.bfloat16) if mixed else nullcontext():
        logits = model(inputs)
    # 已做一次因果移位。前缀、右侧填充的交叉熵为零，每条回复取 token 对数概率之和。
    token_nll = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none",
                                ignore_index=-100).view_as(labels)
    return -token_nll.sum(dim=1)


def dpo_terms(policy, reference, rows, beta, device, mixed):
    inputs, labels = (tensor.to(device) for tensor in pair_batch(rows))
    with torch.no_grad():
        reference_scores = completion_logps(reference, inputs, labels, mixed)
    policy_scores = completion_logps(policy, inputs, labels, mixed)
    chosen, rejected = (policy_scores - reference_scores).chunk(2)
    margin = beta * (chosen - rejected)
    return -F.logsigmoid(margin), margin.detach()


def metrics(losses, margins):
    return torch.stack((losses.detach().sum(), margins.sum(), margins.gt(0).sum(),
                        torch.ones_like(margins).sum()))


def reduce_metrics(totals, world_size):
    if world_size > 1:
        dist.all_reduce(totals)
    loss, margin, wins, count = totals.tolist()
    if count == 0 or not math.isfinite(loss) or not math.isfinite(margin):
        raise RuntimeError("DPO 样本数为零或出现非有限损失")
    return {"loss": loss / count, "reward_margin": margin / count, "preference_accuracy": wins / count,
            "pairs": int(count)}


@torch.no_grad()
def evaluate(policy, reference, pairs, config, device, rank, world_size, mixed):
    policy.eval()
    totals = torch.zeros(4, device=device)
    batch = config["batch_size"]
    for start in range(rank * batch, len(pairs), world_size * batch):
        losses, margins = dpo_terms(policy, reference, pairs[start:start + batch], config["beta"], device, mixed)
        totals += metrics(losses, margins)
    policy.train()
    return reduce_metrics(totals, world_size)


def update(policy, reference, pairs, indices, optimizer, config, device, rank, world_size, mixed, weights):
    totals = torch.zeros(4, device=device)
    stride = world_size * config["batch_size"]
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(indices), stride):
        chunk = indices[start:start + stride]
        local = chunk[rank::world_size]
        # 尾批不足卡数时，空 rank 也参与一次 DDP，但其梯度和统计量均为零。
        rows = [pairs[int(i)] for i in local] or [pairs[int(chunk[0])]]
        sync = world_size == 1 or start + stride >= len(indices)
        with nullcontext() if sync else policy.no_sync():
            losses, margins = dpo_terms(policy, reference, rows, config["beta"], device, mixed)
            weight = world_size / len(indices) if len(local) else 0
            # DDP 对各卡梯度取平均，按全局批量统一归一化。验证指标仍按原始样本计。
            scales = torch.as_tensor(weights[local], device=device) if len(local) else 0
            ((losses * scales).sum() * weight).backward()
        if len(local):
            totals += metrics(losses, margins)
    values = reduce_metrics(totals, world_size)
    torch.nn.utils.clip_grad_norm_(policy.parameters(), config["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return values


def train(config, device, rank, world_size, dry_run):
    _validate_settings(config)
    if not math.isfinite(config["beta"]) or config["beta"] <= 0:
        raise ValueError("beta 必须为有限正数")
    global_batch = config["global_batch_size"]
    if type(global_batch) is not int or global_batch < 1:
        raise ValueError("global_batch_size 必须为正整数")
    data_dir = project_path(config["data_dir"])
    output = output_directory(config)
    parent = project_path(config["parent_checkpoint"]).resolve()
    tokenizer_path = project_path(config["tokenizer"])
    tokenizer, ids = load_sft_tokenizer(tokenizer_path)
    parent_state = torch.load(parent, weights_only=True, mmap=True, map_location="cpu")
    identity = {
        "stage": "dpo", "format_version": 1, "parent_sha256": sha256_file(parent),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "splits_sha256": {s: sha256_file(data_dir / f"{s}.jsonl") for s in ("train", "validation")},
        "settings": {k: config[k] for k in ("beta", "global_batch_size", "epochs", "learning_rate",
                                             "weight_decay", "grad_clip", "warmup_ratio", "seed")},
    }
    if (parent_state.get("stage") not in ("targeted_sft", "sft") or
            parent_state.get("tokenizer_sha256") != identity["tokenizer_sha256"]):
        raise ValueError("父检查点应为使用当前分词器的 SFT 权重")
    spec = ModelConfig(**parent_state["model_config"])
    if spec.vocab_size != tokenizer.get_vocab_size() or config.get("model_size", spec.size) != spec.size:
        raise ValueError("父权重与分词器或配置的模型规格不匹配")

    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        audit = json.loads(manifest_path.read_bytes())
        fingerprint = audit.get("inputs_sha256", {}).get("outputs/tokenizer/tokenizer.json",
                                                          audit.get("tokenizer_sha256"))
        if ((fingerprint and fingerprint != identity["tokenizer_sha256"])
                or audit.get("files_sha256", identity["splits_sha256"]) != identity["splits_sha256"]):
            raise ValueError("偏好数据或分词器指纹不符，请重新执行 bash scripts/dpo.sh prepare")
        if audit.get("target_percent"):
            for name, digest in audit["inputs_sha256"].items():
                if name.endswith("/best.pt") and sha256_file(project_path(name)) != digest:
                    raise ValueError("采集错答的 SFT 权重已变化，请重新采集并准备偏好数据")
    categories = []
    datasets, prompt_hashes = {}, {}
    for split in ("train", "validation"):
        pairs, digests, counts = load_pairs(data_dir / f"{split}.jsonl", tokenizer, ids, spec.max_seq_len,
                                            categories if split == "train" else None)
        datasets[split], prompt_hashes[split] = pairs, digests
        if rank == 0:
            print(f"{split} 可用 {len(pairs):,} 对，超上下文 {counts['overlength']:,} 对，"
                  f"编码后相同 {counts['identical']:,} 对", flush=True)
    if prompt_hashes["train"] & prompt_hashes["validation"]:
        raise ValueError("训练集与验证集存在相同的编码提示，请按提示划分数据")
    train_pairs, val_pairs = datasets["train"], datasets["validation"]
    weights = category_weights(categories)
    if any(categories):
        identity["settings"]["category_weights"] = dict(zip(categories, weights.tolist()))
    per_epoch = math.ceil(len(train_pairs) / global_batch)
    total = per_epoch * config["epochs"]
    step, best_step, best_loss = 0, 0, math.inf
    if rank == 0:
        print(f"DPO {spec.size.upper()} | 参考权重 {parent} | 父 step {parent_state['step']} | "
              f"step {step}/{total} | 每次更新 {global_batch} 对 | {device} × {world_size}", flush=True)

    reference = AtmanLM(spec)
    reference.load_state_dict(parent_state["model"])
    reference.requires_grad_(False).eval().to(device)
    policy = AtmanLM(spec)
    policy.load_state_dict(parent_state["model"])
    policy.to(device)
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if dry_run:
        result = evaluate(policy, reference, val_pairs[:world_size * config["batch_size"]],
                          config, device, rank, world_size, mixed)
        if rank == 0:
            print(f"dry-run 成功，偏好前向结果 {result}，初始同权时预期 loss=ln(2)≈0.6931", flush=True)
        return

    wrapped = policy if world_size == 1 else DistributedDataParallel(
        policy, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    parent_step = parent_state["step"]
    del parent_state
    marks = {math.ceil(total * p / 100) for p in config["save_progress_percent"]} | {total}
    schedule = {**config, "min_learning_rate": config["learning_rate"] * 0.1}
    with training_output(output, device, rank, world_size) as run_output:
        latest, best = run_output / "latest.pt", run_output / "best.pt"
        for epoch in range(config["epochs"]):
            order = np.random.default_rng(config["seed"] + epoch).permutation(len(train_pairs))
            for batch in range(per_epoch):
                indices = order[batch * global_batch:(batch + 1) * global_batch]
                rate = learning_rate(step, total, schedule)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                result = update(wrapped, reference, train_pairs, indices, optimizer, config, device, rank, world_size, mixed, weights)
                step += 1
                if rank == 0 and (step == 1 or step % config["log_interval"] == 0 or step in marks):
                    print(f"DPO step {step}/{total} ({step / total:.1%}) | 当前批 {result} | lr={rate:.3g}", flush=True)
                if step not in marks:
                    continue
                val = evaluate(policy, reference, val_pairs, config, device, rank, world_size, mixed)
                if val["loss"] < best_loss:
                    best_loss, best_step = val["loss"], step
                if rank == 0:
                    snapshot = {**identity, "model_config": vars(spec), "model": policy.state_dict(),
                                "optimizer": optimizer.state_dict(), "parent_step": parent_step, "step": step,
                                "total_steps": total, "best_step": best_step, "best_validation_loss": best_loss,
                                "validation_loss": val["loss"], "validation_metrics": val}
                    atomic_save(latest, snapshot)
                    if best_step == step:
                        _save_best_from_latest(best, snapshot)
                    print(f"验证 step {step} | {val} | 最佳 step {best_step} | 已保存 {latest}", flush=True)
                if world_size > 1:
                    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DPO_CONFIG)
    parser.add_argument("--model", choices=("s", "m"), default="m", help="选择 DPO 的模型规格")
    parser.add_argument("--data-dir", help="覆盖配置的偏好数据目录，用于同一起点的数据对照")
    parser.add_argument("--output-dir", help="覆盖配置的检查点输出目录")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="读取数据、校验权重、验证一批前向")
    args = parser.parse_args()
    config = load_config(project_path(args.config), args.model)
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.output_dir:
        config["output_dir"] = args.output_dir
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device(args.device)
        if args.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
    if world > 1:
        if device.type == "mps":
            parser.error("MPS 仅支持单进程")
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(config, device, rank, world, args.dry_run)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
