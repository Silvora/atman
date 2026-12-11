# Atman · Small Chinese Language Models

[中文](README.md) · English

Atman trains Chinese language models from scratch in PyTorch. The base models continue text prompts. After instruction tuning, they can hold multi-turn conversations in the browser.

S and M share an 8,192-token vocabulary, a 512-token training window, and the same training workflow.

**Tokenization and encoding → pretraining → SFT → DPO → reinforcement learning → optional domain fine-tuning**

| Model | Parameters | Layers | Hidden size | Attention heads |
| --- | ---: | ---: | ---: | ---: |
| S | 29,893,120 | 8 | 512 | 8 |
| M | 91,245,312 | 12 | 768 | 12 |

## Training

These commands train a new model from scratch. The example uses M on two GPUs. Use `s` for S, or `both` to train S then M in any of the four training scripts. Wait for each background stage to finish before running the next command.

```bash
bash scripts/pretrain.sh m 0,1
bash scripts/sft.sh m 0,1
bash scripts/dpo.sh prepare
bash scripts/dpo.sh m 0,1
bash scripts/rl.sh prepare
bash scripts/rl.sh m 0,1
```

One SFT run uses both general and task-specific data. DPO loads the SFT `best.pt`. Reinforcement learning loads the DPO `best.pt` and scores online samples against verifiable answers.

Tool calls run at inference time. `src/agents/` contains a calculator example and is where future MCP integrations will live.

## Guides

- [Installation, data preparation, and pretraining](docs/pretraining.en.md)
- [Instruction tuning, preference optimization, and evaluation](docs/sft.en.md)
- [Multitask data sources and how to rebuild the dataset](docs/sft_sources.en.md)
- [Export models and try them in the browser](docs/sft.en.md)
