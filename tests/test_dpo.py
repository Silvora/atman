import json
import math
from pathlib import Path
import unittest

import numpy as np
import torch

from src.alignment.dpo_train import completion_logps, dpo_terms, pair_batch


class NextTokenTable(torch.nn.Module):
    """每个输入 token 对应一行固定 logits，方便手算两个回答的概率。"""

    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.zeros(8, 8))

    def forward(self, inputs):
        return self.scores[inputs]


class DPOTests(unittest.TestCase):
    def setUp(self):
        # 4 是共同提示末尾的助手起始标记。两条回复都以 7 结束。
        self.rows = [(np.array([1, 4]), np.array([3, 7]), np.array([2, 5, 7]))]

    def test_each_model_uses_its_own_sft_checkpoints(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        outputs = set()
        for size in ("s", "m"):
            with self.subTest(size=size):
                general = json.loads((configs / f"sft_{size}.json").read_text())
                multitask = json.loads((configs / f"sft_multitask_{size}.json").read_text())
                dpo = json.loads((configs / f"dpo_{size}.json").read_text())
                self.assertEqual(multitask["model_size"], size)
                self.assertEqual(dpo["model_size"], size)
                self.assertEqual(Path(multitask["parent_checkpoint"]), Path(general["output_dir"]) / "best.pt")
                self.assertEqual(Path(dpo["parent_checkpoint"]), Path(multitask["output_dir"]) / "best.pt")
                for config in (general, multitask, dpo):
                    self.assertNotIn(config["output_dir"], outputs)
                    outputs.add(config["output_dir"])

    def test_completion_counts_end_and_ignores_prefix_and_padding(self):
        inputs, labels = pair_batch(self.rows)
        self.assertEqual(labels.tolist(), [[-100, 3, 7, -100], [-100, 2, 5, 7]])
        scores = completion_logps(NextTokenTable(), inputs, labels, mixed=False)
        torch.testing.assert_close(scores, -torch.tensor([2., 3.]) * math.log(8))

    def test_preference_update_direction_and_frozen_reference(self):
        policy, reference = NextTokenTable(), NextTokenTable()
        def forward():
            return dpo_terms(policy, reference, self.rows, 0.1, torch.device("cpu"), False)
        loss, margin = forward()
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        self.assertEqual(margin.item(), 0)
        loss.sum().backward()
        self.assertIsNone(reference.scores.grad)
        self.assertLess(policy.scores.grad[4, 3].item(), 0)
        self.assertGreater(policy.scores.grad[4, 2].item(), 0)
        with torch.no_grad():
            policy.scores[4, 3] += 1
        self.assertLess(forward()[0].item(), loss.item())
