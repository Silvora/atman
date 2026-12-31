"""用短对话逐个检查真正参与 SFT 损失计算的 token。"""

from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alignment.data import SFTDataset, collate_batch, prepare_data
from src.pretraining.data import SPECIAL_TOKENS, sha256_file
from src.model import AtmanLM, ModelConfig
from src.alignment.dpo import train as dpo_train
from src.alignment.sft import training
from src.utils.training_config import DPO_CONFIG, SFT_CONFIG, load_config


class SFTDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        words = "rule question first follow second extra pending validation heldout long tail".split()
        self.vocab = {word: i for i, word in enumerate([*SPECIAL_TOKENS, *words])}
        tokenizer = Tokenizer(models.WordLevel(self.vocab, unk_token="<|unk|>"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer.add_special_tokens(SPECIAL_TOKENS)
        self.tokenizer = self.root / "tokenizer.json"
        tokenizer.save(str(self.tokenizer))
        self.cache = self.root / "encoded"
        self.valid = self.write_dialogue("validation", [("user", "validation"), ("assistant", "heldout")])

    def write_dialogue(self, name, turns):
        path = self.root / f"{name}.parquet"
        messages = [{"role": role, "content": content} for role, content in turns]
        pq.write_table(pa.table({"messages": [messages]}), path)
        return path

    def prepare(self, source, max_length=64):
        prepare_data(source, self.valid, self.tokenizer, self.cache, max_length)
        return SFTDataset(self.cache, "train")

    def test_alignment_stages_start_new_runs_from_configured_parent(self):
        # 8,192 项词表匹配模型契约。只用一层极小模型、一条训练样本。
        spec = ModelConfig(size="s", num_layers=1, hidden_size=16, num_heads=2,
                           intermediate_size=32, max_seq_len=16)
        tokenizer = Tokenizer.from_file(str(self.tokenizer))
        tokenizer.add_tokens([f"_word{i}" for i in range(spec.vocab_size - tokenizer.get_vocab_size())])
        tokenizer.save(str(self.tokenizer))
        source = self.write_dialogue("train", [("user", "question"), ("assistant", "first")])
        self.prepare(source, max_length=16)
        base = self.root / "base.pt"
        torch.save({"stage": "pretrain", "step": 42, "model": AtmanLM(spec).state_dict(), "model_config": asdict(spec),
                    "tokenizer_sha256": sha256_file(self.tokenizer)}, base)
        root = Path(__file__).resolve().parents[1]
        sft = load_config(root / SFT_CONFIG, "s")
        sft.update(parent_checkpoint=str(base), tokenizer=str(self.tokenizer),
                   data_dir=str(self.cache), target_source=str(source), global_batch_size=1,
                   batch_size=1, epochs=1, output_dir=str(self.root / "sft"))
        dpo_dir = self.root / "pairs"
        dpo_dir.mkdir()
        for split, prompt in (("train", "question"), ("validation", "validation")):
            pair = {"messages": [{"role": "user", "content": prompt}], "chosen": "first", "rejected": "second"}
            (dpo_dir / f"{split}.jsonl").write_text(json.dumps(pair) + "\n")
        dpo = load_config(root / DPO_CONFIG, "s")
        dpo.update(parent_checkpoint=str(self.root / "sft/best.pt"), tokenizer=str(self.tokenizer),
                   data_dir=str(dpo_dir), global_batch_size=1, epochs=1, output_dir=str(self.root / "dpo"))
        device = torch.device("cpu")
        stages = [(sft, 2, lambda cfg: training.run_targeted(cfg, device, from_pretrain=True)),
                  (dpo, 1, lambda cfg: dpo_train.train(cfg, device, 0, 1, dry_run=False))]
        for config, expected_steps, run in stages:
            with self.subTest(output=config["output_dir"]), redirect_stdout(io.StringIO()):
                run(config)
                latest = Path(config["output_dir"]) / "latest.pt"
                first = torch.load(latest, weights_only=True)
                latest.write_bytes(b"incomplete previous run")
                if config is dpo:
                    dpo_train.train(config, device, 0, 1, dry_run=True)
                    self.assertEqual(latest.read_bytes(), b"incomplete previous run")
                    self.assertEqual(list(self.root.glob("dpo_*")), [])
                run(config)
                self.assertFalse(latest.parent.is_symlink())
                fresh = torch.load(latest, weights_only=True)
                self.assertEqual(fresh["step"], expected_steps)
                self.assertEqual(next(iter(fresh["optimizer"]["state"].values()))["step"].item(), expected_steps)
                self.assertEqual(fresh["parent_sha256"], sha256_file(Path(config["parent_checkpoint"])))
                for name, tensor in first["model"].items():
                    torch.testing.assert_close(fresh["model"][name], tensor, rtol=0, atol=0)

    def test_multiturn_masks_history_and_predicts_real_turn_end(self):
        source = self.write_dialogue("train", [
            ("system", "rule"), ("user", "question"), ("assistant", "first"),
            ("user", "follow"), ("assistant", "second extra"), ("user", "pending"),
        ])
        dataset = self.prepare(source)
        self.assertEqual(len(dataset), 2)
        end = self.vocab["<|end|>"]
        for (ids, targets), answer in zip(dataset, ["first", "second extra"], strict=True):
            expected = [self.vocab[word] for word in answer.split()] + [end]
            positions = torch.where(targets != -100)[0]
            self.assertEqual(targets[positions].tolist(), expected)
            # 第一处被监督的位置必须由助手角色预测回复首词，最后一词预测轮次结束。
            self.assertEqual(ids[positions].tolist(), [self.vocab["<|assistant|>"], *expected[:-1]])
            self.assertIn(self.vocab["rule"], ids.tolist())
            self.assertIn(self.vocab["question"], ids.tolist())
            if answer.startswith("second"):
                self.assertIn(self.vocab["first"], ids.tolist())
                self.assertIn(self.vocab["follow"], ids.tolist())
        valid_ids, valid_targets = SFTDataset(self.cache, "validation")[0]
        self.assertIn(self.vocab["validation"], valid_ids.tolist())
        self.assertEqual(valid_targets[valid_targets != -100].tolist(), [self.vocab["heldout"], end])

    def test_long_answer_windows_count_each_target_once(self):
        prompt = " ".join(["question"] * 100)
        answer = " ".join(["long"] * 80 + ["tail"])
        dataset = self.prepare(self.write_dialogue("long", [("user", prompt), ("assistant", answer)]), 16)
        self.assertGreater(len(dataset), 1)
        targets = []
        for ids, labels in dataset:
            self.assertEqual(ids.shape, labels.shape)
            self.assertLessEqual(len(ids), 16)
            kept = labels[labels != -100].tolist()
            self.assertTrue(kept)
            targets.extend(kept)
        self.assertEqual(targets, [self.vocab["long"]] * 80 + [self.vocab["tail"], self.vocab["<|end|>"]])

    def test_rebuild_changed_source_and_protect_unrelated_files(self):
        first = self.write_dialogue("first", [("user", "question"), ("assistant", "first")])
        second = self.write_dialogue("second", [("user", "question"), ("assistant", "second")])
        self.prepare(first)
        old = (self.cache / "manifest.json").read_bytes()
        self.prepare(second)
        self.assertNotEqual((self.cache / "manifest.json").read_bytes(), old)
        other = self.cache / "notes.txt"
        other.write_text("keep", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.prepare(first)
        self.assertEqual(other.read_text(encoding="utf-8"), "keep")

    def test_padding_and_reusing_completed_cache(self):
        source = self.write_dialogue("short", [("user", "question"), ("assistant", "first")])
        dataset = self.prepare(source)
        x, y = dataset[0]
        inputs, labels = collate_batch([(x, y), (x[:-1], y[:-1])])
        self.assertTrue(torch.equal(inputs[0], x))
        self.assertTrue(torch.equal(labels[0], y))
        self.assertEqual(inputs[1, -1].item(), self.vocab["<|pad|>"])
        self.assertEqual(labels[1, -1].item(), -100)
        files = {p: p.stat().st_mtime_ns for p in self.cache.rglob("*") if p.is_file()}
        self.assertTrue(files)
        self.prepare(source)
        for path, mtime in files.items():
            self.assertEqual(path.stat().st_mtime_ns, mtime, path.name)

    def test_default_split_assigns_whole_duplicate_dialogues_together(self):
        # 相同对话存在两份，回复长度用二进制单词序列编码，便于逐条核对所属集合。
        rows = []
        for index in range(512):
            answer = " ".join("first" if bit == "1" else "second" for bit in format(index, "09b"))
            rows.append([{"role": "user", "content": "question"}, {"role": "assistant", "content": answer}])
        source = self.root / "all.parquet"
        pq.write_table(pa.table({"messages": rows + rows}), source)
        prepare_data(source, None, self.tokenizer, self.cache, 64)
        sets = []
        for split in ("train", "validation"):
            dataset = SFTDataset(self.cache, split)
            answers = {tuple(y[y != -100].tolist()) for _, y in dataset}
            self.assertTrue(answers)
            sets.append(answers)
        self.assertFalse(sets[0] & sets[1])
        self.assertEqual(len(sets[0] | sets[1]), len(rows))


if __name__ == "__main__":
    unittest.main()
