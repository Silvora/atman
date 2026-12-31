"""使用实际 S 模型与本地短语料，验证新训练、梯度累积和多卡一致性。"""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pretraining.tokenization import run as tokenize
from src.pretraining.training import TokenBlocks, atomic_save, load_inputs, sha256_file, train, validate_config
from src.utils.training_config import PRETRAIN_CONFIG, load_config


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="atman integration ")
        cls.root = Path(cls.temporary.name)
        generator = random.Random(123)
        alphabet = "abcdefghijklmnopqrstuvwxyz" + "".join(chr(0x4e00 + i) for i in range(160))
        rows = ["".join(generator.choices(alphabet, k=180)) + f" 第{i}篇。" for i in range(1000)]
        source = cls.root / "fixture.parquet"
        pq.write_table(pa.table({"text": rows}), source)
        config = json.loads((ROOT / "configs/tokenizer.json").read_text())
        config.pop("supplement_dir", None)  # 本地测试只使用生成的 Parquet。
        config.update(source=str(source), source_sha256=sha256_file(source), processed_dir="processed",
                      tokenized_dir="tokens", tokenizer_dir="tokenizer", min_frequency=1,
                      validation_fraction=0.1, test_fraction=0.1)
        path = cls.root / "tokenizer-config.json"
        path.write_text(json.dumps(config))
        with redirect_stdout(io.StringIO()):
            cls.manifest = tokenize(path, cls.root)
        # 截取真实编码得到的 5 个训练窗口；测试跨 epoch 的非整除累积边界。
        token_path = cls.root / "tokens/train.bin"
        token_path.write_bytes(token_path.read_bytes()[:(5 * 16 + 1) * 2])
        cls.manifest["files"]["train"].update(tokens=81, sha256=sha256_file(token_path))
        (cls.root / "tokens/manifest.json").write_text(json.dumps(cls.manifest))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def config(self, name, **overrides):
        value = load_config(ROOT / PRETRAIN_CONFIG, "s")
        value.pop("checkpoint_percentages", None)
        value.update(data_dir=str(self.root / "tokens"), tokenizer_path=str(self.root / "tokenizer/tokenizer.json"),
                     output_dir=str(self.root / name), log_dir=str(self.root / (name + "-logs")),
                     device="cpu", sequence_length=16, batch_size=2, gradient_accumulation=2,
                     epochs=2, max_steps=None, sample_tokens=0, cpu_threads=2, eval_batches=1,
                     eval_interval=2, save_interval=2)
        value.update(overrides)
        path = self.root / f"{name}-config.json"
        path.write_text(json.dumps(value))
        return path, value

    def execute(self, path, **kwargs):
        with redirect_stdout(io.StringIO()):
            return train(path, **kwargs)

    def test_percentage_schedule_saves_coincident_percentages_once(self):
        path, config = self.config("percentage-save", batch_size=1, gradient_accumulation=1, max_steps=9)
        config["model"].update(num_layers=1, hidden_size=16, intermediate_size=32, num_heads=2)
        # 按总共 9 步计算，61% 与 64% 均落在第 6 步，99% 与终点同为第 9 步。
        config.pop("save_interval")
        config.pop("eval_interval")
        config["checkpoint_percentages"] = [10, 25, 61, 64, 99]
        path.write_text(json.dumps(config))
        with patch("src.pretraining.training.atomic_save", wraps=atomic_save) as save:
            self.execute(path)
        expected = [0, 1, 3, 6, 9]
        saved_steps = [call.args[1]["progress"]["step"] for call in save.call_args_list
                       if call.args[0].name == "latest.pt"]
        self.assertEqual(saved_steps, expected)
        logs = sorted(Path(config["log_dir"]).glob("*.jsonl"))
        validations = [record["step"] for log in logs for line in log.read_text().splitlines()
                       if (record := json.loads(line))["event"] == "validation"]
        self.assertEqual(validations, expected)

    def test_percentage_schedule_configuration(self):
        _, config = self.config("percentage-validation")
        with self.assertRaises(ValueError):
            validate_config(dict(config, checkpoint_percentages=[10, 25]))
        config.pop("save_interval")
        config.pop("eval_interval")
        validate_config(dict(config, checkpoint_percentages=[10, 25]))
        for invalid in (None, [], 25, [True], [10.5], [0], [101], [50, 25], [25, 25]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_config(dict(config, checkpoint_percentages=invalid))

    def test_percentage_checkpoints_allow_intermediate_validation_without_writing_weights(self):
        path, config = self.config("percentage-metrics", batch_size=1, gradient_accumulation=1, epochs=1)
        config.pop("save_interval")
        config["checkpoint_percentages"] = [50, 100]
        config["model"].update(num_layers=1, hidden_size=16, intermediate_size=32, num_heads=2)
        path.write_text(json.dumps(config))
        # 五次验证中，第 2、4 步给出更低的 loss，只记录指标。比较最佳权重时只考虑保存点。
        metrics = [{"validation_loss": value} for value in (5.0, 0.1, 3.0, 0.05, 2.0)]
        with patch("src.pretraining.training.evaluate", side_effect=metrics) as evaluate, \
             patch("src.pretraining.training.atomic_save", wraps=atomic_save) as save:
            self.execute(path)
        self.assertEqual(evaluate.call_count, 5)
        latest = [c.args[1]["progress"]["step"] for c in save.call_args_list if c.args[0].name == "latest.pt"]
        best = [c.args[1]["step"] for c in save.call_args_list if c.args[0].name == "best.pt"]
        self.assertEqual(latest, [0, 3, 5])
        self.assertEqual(best, latest)

    def test_complete_pipeline(self):
        path, config = self.config("continuous", sample_tokens=2, sample_prompts=["中文"])
        result = self.execute(path)
        self.assertEqual((result["step"], result["tokens_seen"]), (4, 160))
        self.assertEqual((result["epoch"], result["position"]), (1, 5))
        first_logs = []
        for file in Path(config["log_dir"]).glob("*.jsonl"):
            first_logs += [json.loads(line) for line in file.read_text().splitlines()]
        train_logs = [record for record in first_logs if record["event"] == "train"]
        self.assertEqual([r["tokens"] for r in train_logs], [64, 16, 64, 16])
        self.assertTrue(all(np.isfinite(r["grad_norm"]) for r in train_logs))
        validation = [record for record in first_logs if record["event"] == "validation"]
        self.assertTrue(all(len(record["samples"]) == 1 for record in validation))
        # 第二遍仍来自同样5个窗口的小语料，检查模型确实能学习。
        self.assertLess(train_logs[2]["loss"], train_logs[0]["loss"])

    def test_existing_checkpoint_is_never_loaded_on_rerun(self):
        path, config = self.config("fresh-run")
        config["model"].update(num_layers=1, hidden_size=16, intermediate_size=32, num_heads=2)
        path.write_text(json.dumps(config))
        self.execute(path)
        latest = Path(config["output_dir"]) / "latest.pt"
        # 即使上次的文件不完整，新训练仍须从随机初始化的权重开始。
        latest.write_bytes(b"interrupted write")
        with patch("torch.load", side_effect=AssertionError("unexpected checkpoint load")):
            result = self.execute(path, steps_this_run=1)
        self.assertEqual((result["step"], result["tokens_seen"]), (1, 64))
        state = torch.load(latest, weights_only=True)
        self.assertEqual(state["progress"], result)
        logs = list(Path(config["log_dir"]).glob("*.jsonl"))
        self.assertEqual(logs, [Path(config["log_dir"]) / "fresh-run.jsonl"])
        records = [json.loads(line) for line in logs[0].read_text().splitlines()]
        self.assertEqual([r["step"] for r in records if r["event"] == "start"], [0])
        self.assertEqual(max(r["step"] for r in records), 1)
        self.assertFalse(latest.parent.is_symlink())

    def test_model_dimensions_from_training_config(self):
        path, config = self.config("custom-architecture")
        config["model"].update(num_layers=2, hidden_size=32, intermediate_size=48,
                               num_heads=4, rope_theta=8000.0, norm_eps=1e-5)
        path.write_text(json.dumps(config))
        self.execute(path, steps_this_run=1)

        checkpoint = torch.load(self.root / "custom-architecture/latest.pt", weights_only=True)
        expected = dict(config["model"], size="s", max_seq_len=config["sequence_length"])
        self.assertEqual(checkpoint["model_config"], expected)
        weights = checkpoint["model"]
        self.assertEqual(tuple(weights["token_embedding.weight"].shape), (8192, 32))
        self.assertEqual(tuple(weights["blocks.1.feed_forward.up.weight"].shape), (48, 32))
        self.assertNotIn("blocks.2.attention.qkv.weight", weights)

    def test_output_must_leave_inputs_in_place(self):
        path, config = self.config("output-near-inputs")
        for key in ("data_dir", "tokenizer_path"):
            output = Path(config[key])
            if key == "tokenizer_path":
                output = output.parent
            path.write_text(json.dumps(dict(config, output_dir=str(output))))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "输出目录"):
                self.execute(path)
            self.assertTrue(Path(config[key]).exists())

    def test_gradient_accumulation_matches_larger_batch(self):
        accum, _ = self.config("accum", batch_size=1, gradient_accumulation=4)
        batch, _ = self.config("batch", batch_size=4, gradient_accumulation=1)
        self.execute(accum, steps_this_run=1)
        self.execute(batch, steps_this_run=1)
        first = torch.load(self.root / "accum/latest.pt", weights_only=True)
        second = torch.load(self.root / "batch/latest.pt", weights_only=True)
        # 矩阵内核累加顺序可以造成微小舍入差异。
        for name, parameter in first["model"].items():
            torch.testing.assert_close(parameter, second["model"][name], rtol=1e-4, atol=2e-6, msg=name)

    @unittest.skipUnless(torch.distributed.is_available() and torch.distributed.is_gloo_available(),
                         "双进程 CPU 测试需要 Gloo")
    def test_single_and_two_workers_train_the_same_global_batches(self):
        # 每个 epoch 的五个窗口分成 4 + 1；最后一批只有一个 rank 拿到真实样本。
        model = dict(num_layers=1, hidden_size=32, intermediate_size=48, num_heads=4,
                     vocab_size=8192, rope_theta=10000.0, norm_eps=1e-6)
        options = dict(model=model, model_size="m", batch_size=1, gradient_accumulation=4, cpu_threads=1)
        reference_path, ref_config = self.config("single-worker", **options)
        distributed_path, config = self.config("two-workers", **options)
        self.execute(reference_path)

        settings = {key: value for key, value in config.items() if key != "model_size"}
        distributed_path.write_text(json.dumps({"m": settings}))
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                   "--module", "src.pretraining.pretrain", "--config", str(distributed_path), "--model", "m"]
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90,
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        output = Path(config["output_dir"])
        distributed = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
        self.assertEqual(distributed["progress"]["step"], 4)
        self.assertEqual(distributed["progress"]["tokens_seen"], 160)
        reference = torch.load(Path(ref_config["output_dir"]) / "latest.pt", weights_only=True)
        for name, weight in reference["model"].items():
            torch.testing.assert_close(weight, distributed["model"][name], rtol=1e-4, atol=2e-6, msg=name)

        def training_records(paths):
            return [record for path in sorted(paths) for line in path.read_text().splitlines()
                    if (record := json.loads(line))["event"] == "train"]

        # 只有主进程写日志，损失和梯度范数按全局 token 统计。
        files = list(Path(config["log_dir"]).glob("*.jsonl"))
        self.assertEqual(len(files), 1)
        records = training_records(files)
        reference_records = training_records(Path(ref_config["log_dir"]).glob("*.jsonl"))
        self.assertEqual([r["step"] for r in records], [1, 2, 3, 4])
        self.assertEqual([r["tokens"] for r in records], [64, 16, 64, 16])
        for actual, expected in zip(records, reference_records):
            self.assertAlmostEqual(actual["loss"], expected["loss"], places=5)
            self.assertAlmostEqual(actual["grad_norm"], expected["grad_norm"], places=5)

    def test_shift_keeps_boundary_targets_and_fingerprint_blocks_mismatch(self):
        path = self.root / "sequence.bin"
        np.arange(14, dtype="<u2").tofile(path)
        blocks = TokenBlocks(path, 14, 4)
        x, y = blocks.batch([0, 1, 2], torch.device("cpu"))
        self.assertEqual(x.tolist(), [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
        self.assertEqual(y.reshape(-1).tolist(), list(range(1, 13)))
        self.assertEqual(blocks.dropped_targets, 1)
        config_path, config = self.config("bad-tokenizer")
        other = self.root / "wrong-tokenizer.json"
        other.write_text("{}")
        config["tokenizer_path"] = str(other)
        with self.assertRaisesRegex(ValueError, "分词器与 token 缓存不匹配"):
            load_inputs(config)


if __name__ == "__main__":
    unittest.main()
