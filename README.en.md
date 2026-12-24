# Atman · Small Chinese Language Models

[中文](README.md) · English

Atman is a family of small Chinese language models trained from scratch in PyTorch for text completion and instruction following.

S and M share an 8,192-token vocabulary, a 1,024-token pretraining window, and the same training workflow.

**Tokenization and encoding → pretraining → SFT → optional DPO → reinforcement learning → optional domain fine-tuning**

| Model | Parameters | Layers | Hidden size | Attention heads |
| --- | ---: | ---: | ---: | ---: |
| S | 29,893,120 | 8 | 512 | 8 |
| M | 91,245,312 | 12 | 768 | 12 |

## Current model evaluation

Both models used the same evaluation sets. S was evaluated on 2026-12-15 and M on 2026-12-12.

| Task | Atman S | Atman M |
| --- | ---: | ---: |
| Field extraction and JSON, exact match | 510/561 | 539/561 |
| Short answers, correct and ended naturally | 14/24 | 20/24 |
| Locker and receipt numbers, exact match | 9/12 | 6/12 |
| Chinese multitask questions with reference answers, exact match | 6/47 | 13/47 |
| Correct turns in multi-turn dialogues | 100/358 | 119/358 |
| Dialogues where every answer was correct and ended naturally | 16/134 | 9/134 |
| Math word problems, numerically correct | 0/383 | 6/383 |

Both models performed well on structured extraction and ended all 24 short answers naturally. M answered more short-answer and Chinese multitask questions correctly. S completed more dialogues with a correct, naturally ending answer at every turn. Both still struggle with follow-up questions and mathematical reasoning.

Scores come from project evaluation sets. [Evaluation methodology](docs/sft.en.md#evaluation)

## Training

These commands train a new model from scratch. The example uses M on two GPUs. Use `s` for S, or `both` to train S then M in any of the four training scripts. Wait for each background stage to finish before running the next command.

```bash
bash scripts/pretrain.sh m 0,1
bash scripts/download_data.sh --sft
bash scripts/sft.sh m 0,1
bash scripts/rl.sh prepare
bash scripts/rl.sh m 0,1
```

One SFT run uses both general and task-specific data. The M workflow above starts reinforcement learning directly from the SFT `best.pt` and scores online samples against verifiable answers. [Optional DPO steps](docs/sft.en.md)

Run `bash scripts/agent_web.sh` or `bash scripts/agent.sh m` for local tools, role coordination and resumable tasks. Use `/auto` for model-directed calls. Install `requirements-mcp.txt` and add `--all` for search, document retrieval and memory. See the [Agent guide](docs/agents.en.md).

## Guides

- [Installation, data preparation, and pretraining](docs/pretraining.en.md)
- [Instruction tuning, preference optimization, and evaluation](docs/sft.en.md)
- [Multitask data sources and how to rebuild the dataset](docs/sft_sources.en.md)
