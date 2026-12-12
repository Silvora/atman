# Atman · Small Chinese Language Models

[中文](README.md) · English

Atman is a family of small Chinese language models trained from scratch in PyTorch for text completion and instruction following.

S and M share an 8,192-token vocabulary, a 512-token training window, and the same training workflow.

**Tokenization and encoding → pretraining → SFT → optional DPO → reinforcement learning → optional domain fine-tuning**

| Model | Parameters | Layers | Hidden size | Attention heads |
| --- | ---: | ---: | ---: | ---: |
| S | 29,893,120 | 8 | 512 | 8 |
| M | 91,245,312 | 12 | 768 | 12 |

## Current model evaluation

Atman M was evaluated on 2026-12-12.

| Task | Result |
| --- | ---: |
| Single-turn field extraction and JSON, exact match | 539/561 |
| Short-answer instructions, correct and stopped | 20/24 |
| Chinese multitask questions with reference answers, exact match | 13/47 |
| Multi-turn dialogues, all turns correct and stopped | 9/134 |
| Math word problems, numerically correct | 6/383 |

**Strengths** include extracting fields in a single turn and following output formats. All 24 short answers ended naturally. **Limitations** include confusing similar fields, with 6 of 12 questions about locker and receipt numbers answered correctly. Follow-up answers can repeat an earlier value, and math word problems often receive well-formatted but incorrect numeric answers.

Scores come from project evaluation sets. [Evaluation methodology](docs/sft.en.md#evaluation)

## Training

These commands train a new model from scratch. The example uses M on two GPUs. Use `s` for S, or `both` to train S then M in any of the four training scripts. Wait for each background stage to finish before running the next command.

```bash
bash scripts/pretrain.sh m 0,1
bash scripts/sft.sh m 0,1
bash scripts/rl.sh prepare
bash scripts/rl.sh m 0,1
```

One SFT run uses both general and task-specific data. The M workflow above starts reinforcement learning directly from the SFT `best.pt` and scores online samples against verifiable answers.

Tool calls run at inference time. `src/agents/` contains a calculator example and is where future MCP integrations will live.

## Guides

- [Installation, data preparation, and pretraining](docs/pretraining.en.md)
- [Instruction tuning, preference optimization, and evaluation](docs/sft.en.md)
- [Multitask data sources and how to rebuild the dataset](docs/sft_sources.en.md)
