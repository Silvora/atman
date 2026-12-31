"""单进程与 DDP 因果语言模型预训练。"""
from contextlib import nullcontext
from dataclasses import asdict
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from tokenizers import Tokenizer

from ..model import AtmanLM, ModelConfig
from ..utils.run_directory import check_directory, fresh_output_directory
from ..utils.training_config import load_config

ROOT = Path(__file__).resolve().parents[2]


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    content = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    path.write_bytes(content)


def atomic_save(path, value):
    temporary = Path(str(path) + ".tmp")
    try:
        # 完整同步数据后才替换旧文件，让延迟报出的写盘错误在替换前暴露。
        with temporary.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

    # 支持目录同步的平台还要提交重命名，确保重启后目录指向新检查点。
    if hasattr(os, "O_DIRECTORY"):
        directory_fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
        finally:
            os.close(directory_fd)


class TokenBlocks:
    """每个窗口取 L+1 个 token，标签只在这里错位一次。

    窗口步长为 L，相邻窗口共享一个边界 token，避免遗漏边界目标。
    文档以 BOS/EOS 分隔，但允许窗口内跨文档注意；尾部不足 L 的目标不使用。
    """

    def __init__(self, path, token_count, sequence_length):
        self.sequence_length = sequence_length
        if Path(path).stat().st_size != token_count * 2:
            raise ValueError(f"token 缓存字节数与 manifest 不一致：{path}")
        self.count = (token_count - 1) // sequence_length
        if self.count < 1:
            raise ValueError(f"{path} 不足一个 {sequence_length}+1 token 窗口")
        self.tokens = np.memmap(path, dtype="<u2", mode="r", shape=(token_count,))
        self.dropped_targets = (token_count - 1) % sequence_length

    def batch(self, indices, device):
        length = self.sequence_length
        rows = np.stack([self.tokens[int(i) * length:int(i) * length + length + 1] for i in indices])
        values = torch.from_numpy(rows.astype(np.int64)).to(device)
        if values.max().item() >= 8192:
            raise ValueError("数据缓存含超出 8192 词表的 token ID，请重新检查分词产物")
        return values[:, :-1], values[:, 1:]


def load_inputs(config, *, verify_bins=True):
    directory = project_path(config["data_dir"])
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("缺少分词缓存；请先运行 bash scripts/train_tokenizer.sh")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("format_version"), manifest.get("dtype"), manifest.get("vocab_size")) != (1, "<u2", 8192):
        raise ValueError("仅支持 format_version=1、uint16 小端、8192 词表的分词缓存")
    tokenizer_path = project_path(config["tokenizer_path"])
    tokenizer_hash = sha256_file(tokenizer_path)
    if tokenizer_hash != manifest["tokenizer_sha256"]:
        raise ValueError("分词器与 token 缓存不匹配，请勿混用不同词表")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != 8192:
        raise ValueError("当前 S/M 模型要求分词器实际词表为 8192")
    for name in ("<|bos|>", "<|eos|>"):
        if tokenizer.token_to_id(name) is None:
            raise ValueError(f"缺少特殊 token：{name}")
    blocks = {}
    # 测试集保持封存；预训练只打开训练集与验证集。
    for name in ("train", "validation"):
        entry = manifest["files"][name]
        path = directory / entry["path"]
        if path.resolve().parent != directory.resolve():
            raise ValueError("缓存文件必须位于 manifest 同一目录")
        if verify_bins:
            print(f"核验 {name} 缓存 SHA-256…", flush=True)
            if sha256_file(path) != entry["sha256"]:
                raise ValueError(f"{name} 缓存 SHA-256 不符，请重新检查分词产物")
        blocks[name] = TokenBlocks(path, entry["tokens"], config["sequence_length"])
    return manifest, sha256_file(manifest_path), tokenizer, blocks


def learning_rate(step, total_steps, config):
    """step 从 0 开始；计划由总预算决定，短测沿用完整预算的学习率曲线。"""
    warmup = min(total_steps, max(1, round(total_steps * config["warmup_ratio"])))
    if step < warmup:
        return config["learning_rate"] * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup - 1)
    return config["min_learning_rate"] + 0.5 * (config["learning_rate"] - config["min_learning_rate"]) * (1 + math.cos(math.pi * progress))


def validate_config(config):
    required = {
        "model_size", "data_dir", "tokenizer_path", "output_dir", "log_dir", "device",
        "sequence_length", "batch_size", "gradient_accumulation", "epochs", "max_steps",
        "learning_rate", "min_learning_rate", "warmup_ratio", "weight_decay", "max_grad_norm",
        "eval_batches", "sample_tokens", "sample_prompts",
        "seed", "cpu_threads",
    }
    if not isinstance(config, dict):
        raise ValueError("预训练配置必须是 JSON 对象")
    if "checkpoint_percentages" in config:
        required.add("checkpoint_percentages")
        percentages = config["checkpoint_percentages"]
        if not isinstance(percentages, list) or not percentages:
            raise ValueError("checkpoint_percentages 必须是非空列表，例如 [10, 25, 50, 75, 100]")
        if any(type(p) is not int or not 1 <= p <= 100 for p in percentages):
            raise ValueError("checkpoint_percentages 只接受 1 到 100 的整数")
        if percentages != sorted(set(percentages)):
            raise ValueError("checkpoint_percentages 须按升序填写且不能重复")
    else:
        required.update({"eval_interval", "save_interval"})
    missing = required - config.keys()
    unknown = config.keys() - required - {"model", "eval_interval"}
    if missing or unknown:
        raise ValueError(f"配置字段有误；缺少 {sorted(missing)}，未知 {sorted(unknown)}")
    for key in config.keys() & {"sequence_length", "batch_size", "gradient_accumulation", "epochs",
                                "eval_interval", "eval_batches", "save_interval", "cpu_threads"}:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} 必须是正整数")
    if config["max_steps"] is not None and (type(config["max_steps"]) is not int or config["max_steps"] <= 0):
        raise ValueError("max_steps 必须是 null 或正整数")
    if config["device"] not in ("auto", "cuda", "cpu"):
        raise ValueError("device 只支持 auto、cuda、cpu")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed 必须是非负整数")
    if type(config["sample_tokens"]) is not int or config["sample_tokens"] < 0:
        raise ValueError("sample_tokens 必须是非负整数")
    if not isinstance(config["sample_prompts"], list) or not all(isinstance(s, str) for s in config["sample_prompts"]):
        raise ValueError("sample_prompts 必须是字符串列表")
    for key in ("learning_rate", "min_learning_rate", "warmup_ratio", "weight_decay", "max_grad_norm"):
        if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]):
            raise ValueError(f"{key} 必须是有限数值")
    if not 0 <= config["min_learning_rate"] <= config["learning_rate"] or config["learning_rate"] <= 0:
        raise ValueError("学习率须满足 0 ≤ min_learning_rate ≤ learning_rate，且 learning_rate > 0")
    if not 0 <= config["warmup_ratio"] <= 1 or config["weight_decay"] < 0 or config["max_grad_norm"] <= 0:
        raise ValueError("预热比例、权重衰减或梯度裁剪设置不合法")


@torch.no_grad()
def evaluate(model, blocks, config, device, autocast):
    model.eval()
    # 固定等间距窗口，限制验证成本；报告的是这一子集的损失。
    count = min(blocks.count, config["batch_size"] * config["eval_batches"])
    indices = np.linspace(0, blocks.count - 1, count, dtype=np.int64)
    total_loss, tokens = 0.0, 0
    for start in range(0, count, config["batch_size"]):
        x, y = blocks.batch(indices[start:start + config["batch_size"]], device)
        with autocast():
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_loss += loss.item()
        tokens += y.numel()
    value = total_loss / tokens
    if not math.isfinite(value):
        raise RuntimeError("验证损失出现 NaN/Inf，停止训练")
    model.train()
    return {"validation_loss": value, "validation_perplexity": math.exp(min(value, 80)), "validation_tokens": tokens}


@torch.no_grad()
def samples(model, tokenizer, config, device, autocast):
    if config["sample_tokens"] == 0:
        return []
    model.eval()
    result = []
    for prompt in config["sample_prompts"]:
        ids = [tokenizer.token_to_id("<|bos|>")] + tokenizer.encode(prompt, add_special_tokens=False).ids
        generated = []
        for _ in range(config["sample_tokens"]):
            context = torch.tensor([ids[-config["sequence_length"]:]], device=device)
            with autocast():
                next_id = int(model(context)[0, -1].argmax())
            ids.append(next_id)
            generated.append(next_id)
            if next_id == tokenizer.token_to_id("<|eos|>"):
                break
        result.append({"prompt": prompt, "continuation": tokenizer.decode(generated, skip_special_tokens=False)})
    model.train()
    return result


def train(config_path, *, model_size="s", steps_this_run=None):
    config_path = project_path(config_path)
    config = load_config(config_path, model_size)
    validate_config(config)
    if steps_this_run is not None and steps_this_run <= 0:
        raise ValueError("本次更新步数必须为正")
    model_config = ModelConfig.from_pretrain_config(config)
    output = project_path(config["output_dir"])
    inputs = (config_path, project_path(config["data_dir"]), project_path(config["tokenizer_path"]))
    if any(path.resolve().is_relative_to(output.resolve()) for path in inputs):
        raise ValueError("训练输出目录不能包含配置、编码数据或分词器")
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    require_cuda = os.environ.get("ATMAN_REQUIRE_CUDA") == "1"
    if require_cuda and config["device"] == "cpu":
        raise ValueError("--gpus 要求配置中的 device 为 auto 或 cuda")
    use_cuda = require_cuda or config["device"] == "cuda" or (config["device"] == "auto" and torch.cuda.is_available())
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前 atman 环境无法使用 GPU，请检查 PyTorch 构建和驱动")
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        if local_rank >= torch.cuda.device_count():
            raise ValueError(f"本地进程 {local_rank} 超出可见 GPU 范围")
        torch.cuda.set_device(device)
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if bf16 else nullcontext
    torch.set_num_threads(config["cpu_threads"])
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if use_cuda:
        torch.cuda.manual_seed_all(config["seed"])
        torch.cuda.reset_peak_memory_stats()
    manifest, manifest_hash, tokenizer, blocks = load_inputs(config, verify_bins=(rank == 0))
    effective_batch = config["batch_size"] * config["gradient_accumulation"]
    updates_per_epoch = math.ceil(blocks["train"].count / effective_batch)
    total_steps = updates_per_epoch * config["epochs"]
    if config["max_steps"] is not None:
        total_steps = min(total_steps, config["max_steps"])
    distributed = world_size > 1
    if distributed:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    try:
        with fresh_output_directory(output) if rank == 0 else nullcontext(output) as run_output:
            if distributed:
                dist.barrier(device_ids=[local_rank] if use_cuda else None)
            progress = _run(config, model_config, run_output, run_output / "latest.pt", blocks, manifest, manifest_hash,
                            tokenizer, device, autocast, bf16, total_steps, steps_this_run,
                            rank, world_size)
            if distributed:
                dist.barrier()
            return progress
    finally:
        if distributed:
            dist.destroy_process_group()


def _run(config, model_config, output, latest, blocks, manifest, manifest_hash,
         tokenizer, device, autocast, bf16, total_steps, steps_this_run, rank, world_size):
    primary = rank == 0
    model = AtmanLM(model_config).to(device)
    # 不对 RMSNorm 等一维参数做权重衰减。共享词向量只进入优化器一次。
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": config["weight_decay"]},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ], lr=config["learning_rate"], betas=(0.9, 0.95))
    progress = {"step": 0, "tokens_seen": 0, "epoch": 0, "position": 0, "best_validation_loss": float("inf")}
    train_model = model
    if world_size > 1:
        train_model = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False,
        )
    environment = {"python": sys.version, "executable": sys.executable, "torch": str(torch.__version__),
                   "numpy": np.__version__, "platform": platform.platform(), "device": str(device),
                   "device_name": torch.cuda.get_device_name() if device.type == "cuda" else platform.machine(),
                   "world_size": world_size, "cuda_runtime": torch.version.cuda, "precision": "bf16" if bf16 else "fp32"}
    if primary:
        write_json(output / "config.json", config)
        write_json(output / "model_config.json", asdict(model_config))
        write_json(output / "data_manifest.json", manifest)
        shutil.copyfile(project_path(config["tokenizer_path"]), output / "tokenizer.json")
    logs = project_path(config["log_dir"])
    log_path = logs / f"{output.name}.jsonl"
    if primary:
        check_directory(logs)
        logs.mkdir(parents=True, exist_ok=True)
        if log_path.is_symlink() or (log_path.exists() and not log_path.is_file()):
            raise ValueError(f"训练日志应为普通文件：{log_path}")
        print(f"模型 {config['model_size'].upper()}：{sum(p.numel() for p in model.parameters()):,} 参数；设备 {device}；world_size={world_size}；精度 {environment['precision']}", flush=True)
        print(f"新训练从第 0 步开始，总预算 {total_steps:,} 次更新，日志 {log_path}", flush=True)
    stop_step = min(total_steps, steps_this_run) if steps_this_run else total_steps
    # 百分比按整次训练预算换算，向上取整到第一次达到目标的更新。同一步只落盘一次。
    # 短测最后一步也保存结果。
    checkpoint_steps = {stop_step}
    percentages = config.get("checkpoint_percentages")
    eval_interval = config.get("eval_interval")
    if percentages:
        checkpoint_steps.update((total_steps * p + 99) // 100 for p in percentages)

    def checkpoint_state():
        return {"format_version": 1, "config": config, "model_config": asdict(model_config),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "progress": dict(progress),
                "total_steps": total_steps, "manifest_sha256": manifest_hash,
                "tokenizer_sha256": manifest["tokenizer_sha256"], "environment": environment,
                "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": [torch.cuda.get_rng_state(device)] if device.type == "cuda" else None}

    with log_path.open("w", encoding="utf-8") if primary else nullcontext() as logfile:
        def log(event, **fields):
            if not primary:
                return
            record = {"event": event, "step": progress["step"], **fields}
            logfile.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            logfile.flush()

        log("start", total_steps=total_steps, environment=environment,
            manifest_sha256=manifest_hash, train_blocks=blocks["train"].count,
            train_dropped_targets_per_epoch=blocks["train"].dropped_targets,
            validation_dropped_targets=blocks["validation"].dropped_targets)

        def run_validation(*, save_best):
            metrics = evaluate(model, blocks["validation"], config, device, autocast)
            log("validation", **metrics, samples=samples(model, tokenizer, config, device, autocast))
            print(f"验证 step={progress['step']} loss={metrics['validation_loss']:.4f}", flush=True)
            best_path = output / "best.pt"
            if save_best and (metrics["validation_loss"] < progress["best_validation_loss"] or not best_path.is_file()):
                atomic_save(best_path, {"format_version": 1, "model": model.state_dict(),
                    "model_config": asdict(model_config), "step": progress["step"], **metrics,
                    "tokenizer_sha256": manifest["tokenizer_sha256"], "manifest_sha256": manifest_hash})
                progress["best_validation_loss"] = metrics["validation_loss"]

        if primary:
            run_validation(save_best=True)
            atomic_save(latest, checkpoint_state())
        model.train()
        order_epoch, order = None, None
        while progress["step"] < stop_step:
            if progress["position"] >= blocks["train"].count:
                progress["epoch"] += 1
                progress["position"] = 0
            if order_epoch != progress["epoch"]:
                # 每一轮用 seed 和 epoch 确定打乱顺序。
                order = np.random.default_rng(config["seed"] + progress["epoch"]).permutation(blocks["train"].count)
                order_epoch = progress["epoch"]
            effective_batch = config["batch_size"] * config["gradient_accumulation"]
            selected = order[progress["position"]:progress["position"] + effective_batch]
            target_tokens = len(selected) * config["sequence_length"]
            rate = learning_rate(progress["step"], total_steps, config)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            # 每步先选全局窗口，再分给各进程。因此换卡数不会改变训练预算或选中的窗口。
            local_indices = selected[rank::world_size]
            has_data = len(local_indices) > 0
            if not has_data:
                # 尾批可能少于进程数。空进程以零梯度参与最后一次 DDP 同步。
                local_indices = selected[:1]
            microbatch = config["batch_size"]
            for start in range(0, len(local_indices), microbatch):
                sync = world_size == 1 or start + microbatch >= len(local_indices)
                with nullcontext() if sync else train_model.no_sync():
                    x, y = blocks["train"].batch(local_indices[start:start + microbatch], device)
                    with autocast():
                        logits = train_model(x)
                        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
                    if not has_data:
                        loss = loss * 0.
                    # DDP 对梯度取各进程平均，再还原为全局 token 平均。
                    (loss * (world_size / target_tokens)).backward()
                    loss_sum += loss.detach()
            if world_size > 1:
                dist.all_reduce(loss_sum)
            if not torch.isfinite(loss_sum):
                raise RuntimeError("训练损失出现 NaN/Inf；保留已有检查点，停止本次运行")
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            progress["position"] += len(selected)
            progress["step"] += 1
            progress["tokens_seen"] += target_tokens
            metrics = {"loss": loss_sum.item() / target_tokens, "learning_rate": rate,
                       "grad_norm": float(grad_norm), "tokens": target_tokens,
                       "tokens_seen": progress["tokens_seen"], "epoch": progress["epoch"] + 1,
                       "train_seconds": elapsed, "tokens_per_second": target_tokens / elapsed,
                       "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None}
            log("train", **metrics)
            if primary:
                step = progress["step"]
                print(f"step {step}/{total_steps} loss={metrics['loss']:.4f} lr={rate:.3g} token/s={metrics['tokens_per_second']:.0f}", flush=True)
                save_due = step in checkpoint_steps
                eval_due = save_due or (eval_interval is not None and step % eval_interval == 0)
                if percentages is None:  # 旧配置可以分别按步数验证和保存。
                    save_due = save_due or step % config["save_interval"] == 0
                if eval_due:
                    run_validation(save_best=save_due or percentages is None)
                if save_due:
                    atomic_save(latest, checkpoint_state())
                    print(f"已保存 latest.pt，训练总进度 {step / total_steps:.2%}（第 {step} 步）", flush=True)
        log("end", tokens_seen=progress["tokens_seen"], completed=progress["step"] == total_steps)
    if primary:
        print(f"检查点已保存：{latest}", flush=True)
    return progress
