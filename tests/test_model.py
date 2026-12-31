"""用真实 S/M 结构验证因果性、参数账本和保存重载，无需下载数据。"""

from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import AtmanLM, ModelConfig
from src.web.export_onnx import ROOT as EXPORT_ROOT, NextToken


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)

    def test_parameter_counts_and_tied_weights(self) -> None:
        for size, expected in (("s", 29_893_120), ("m", 91_245_312)):
            # meta 设备保留全部结构和参数形状，不为统计分配数百 MB 的权重。
            with torch.device("meta"):
                model = AtmanLM(ModelConfig.from_size(size, max_seq_len=16))
            self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), expected)
            self.assertIs(model.token_embedding.weight, model.lm_head.weight)

    def test_web_export_uses_project_root_and_last_token(self) -> None:
        # 导出器位于 src/web，权重和静态站点仍从项目根目录定位。
        self.assertEqual(EXPORT_ROOT, Path(__file__).resolve().parents[1])
        config = ModelConfig(num_layers=1, hidden_size=16, intermediate_size=32, num_heads=2)
        model = AtmanLM(config).eval()
        wrapper = NextToken(model)
        with torch.inference_mode():
            for length in (1, 7):
                tokens = torch.arange(length).unsqueeze(0)
                torch.testing.assert_close(wrapper(tokens), model(tokens)[:, -1])

    def test_future_tokens_do_not_change_prefix(self) -> None:
        torch.manual_seed(7)
        model = AtmanLM(ModelConfig.from_size("s", max_seq_len=16)).eval()
        original = torch.tensor([[1, 29, 403, 77, 81, 2]])
        changed = original.clone()
        changed[:, 3:] = torch.tensor([[202, 513, 17]])
        with torch.no_grad():
            first = model(original)
            second = model(changed)
        torch.testing.assert_close(first[:, :3], second[:, :3], atol=1e-6, rtol=1e-6)
        self.assertFalse(torch.allclose(first[:, 3:], second[:, 3:]))

    def test_backward_and_reload(self) -> None:
        torch.manual_seed(11)
        model = AtmanLM(ModelConfig.from_size("s", max_seq_len=16))
        tokens = torch.tensor([[1, 404, 120, 9, 55, 2], [1, 63, 41, 600, 23, 2]])
        logits = model(tokens[:, :-1])
        self.assertEqual(tuple(logits.shape), (2, 5, 8192))
        loss = F.cross_entropy(logits.reshape(-1, 8192), tokens[:, 1:].reshape(-1))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
        model.zero_grad(set_to_none=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)
            loaded = torch.load(path, weights_only=True)
            restored = AtmanLM(ModelConfig(**loaded["config"]))
            restored.load_state_dict(loaded["model"])
        self.assertIs(restored.token_embedding.weight, restored.lm_head.weight)
        with torch.no_grad():
            torch.testing.assert_close(model(tokens), restored(tokens), rtol=0, atol=0)

    def test_configuration_and_input_checks(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig.from_size("large")
        with self.assertRaises(ValueError):
            ModelConfig.from_size("s", max_seq_len=0)
        with torch.device("meta"):
            model = AtmanLM(ModelConfig.from_size("s", max_seq_len=4))
            with self.assertRaises(ValueError):
                model(torch.empty((1, 5), dtype=torch.int64))
            with self.assertRaises(ValueError):
                model(torch.empty((1, 0), dtype=torch.int64))
            with self.assertRaises(ValueError):
                model(torch.empty((1, 4), dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
