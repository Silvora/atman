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
from src.alignment import training, targeted_training, dpo_train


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
        torch.save({"model": AtmanLM(spec).state_dict(), "model_config": asdict(spec),
                    "tokenizer_sha256": sha256_file(self.tokenizer)}, base)
        configs = Path(__file__).resolve().parents[1] / "configs"
        general = json.loads((configs / "sft_s.json").read_text())
        general.update(base_checkpoint=str(base), tokenizer=str(self.tokenizer), epochs=1, batch_size=1,
                       data_dir=str(self.cache), max_seq_len=16, output_dir=str(self.root / "general"))
        target = json.loads((configs / "sft_multitask_s.json").read_text())
        target.pop("target_passes", None)  # 旧 steps 配置仍可从通用权重启动。
        target.update(parent_checkpoint=str(self.root / "general/best.pt"), tokenizer=str(self.tokenizer),
                      data_dir=str(self.cache), target_source=str(source), steps=1, global_batch_size=1,
                      target_every=1, output_dir=str(self.root / "target"))
        dpo_dir = self.root / "pairs"
        dpo_dir.mkdir()
        for split, prompt in (("train", "question"), ("validation", "validation")):
            pair = {"messages": [{"role": "user", "content": prompt}], "chosen": "first", "rejected": "second"}
            (dpo_dir / f"{split}.jsonl").write_text(json.dumps(pair) + "\n")
        dpo = json.loads((configs / "dpo_s.json").read_text())
        dpo.update(parent_checkpoint=str(self.root / "target/best.pt"), tokenizer=str(self.tokenizer),
                   data_dir=str(dpo_dir), global_batch_size=1, epochs=1, output_dir=str(self.root / "dpo"))
        device = torch.device("cpu")
        stages = [(general, training.run), (target, targeted_training.run),
                  (dpo, lambda cfg, dev: dpo_train.train(cfg, dev, 0, 1, dry_run=False))]
        for config, run in stages:
            with self.subTest(output=config["output_dir"]), redirect_stdout(io.StringIO()):
                run(config, device)
                latest = Path(config["output_dir"]) / "latest.pt"
                first = torch.load(latest, weights_only=True)
                latest.write_bytes(b"incomplete previous run")
                if config is dpo:
                    dpo_train.train(config, device, 0, 1, dry_run=True)
                    self.assertEqual(latest.read_bytes(), b"incomplete previous run")
                    self.assertFalse(list(self.root.glob("dpo.previous-*")))
                if config is target:
                    # 也允许指定完整的父 latest，但专项不继承父阶段的 AdamW 步数。
                    target["parent_checkpoint"] = str(self.root / "general/latest.pt")
                run(config, device)
                fresh = torch.load(latest, weights_only=True)
                self.assertEqual(fresh["step"], 1)
                self.assertEqual(next(iter(fresh["optimizer"]["state"].values()))["step"].item(), 1)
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
