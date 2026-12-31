# Atman · Small Chinese Language Models

[中文](README.md) · English

Atman is a family of small Chinese language models trained from scratch in PyTorch for text completion and instruction following.

S and M share an 8,192-token vocabulary, a 1,024-token pretraining window, and the same training workflow.

**Tokenization and encoding → pretraining → SFT → optional DPO → reinforcement learning → optional tool distillation**

| Model | Parameters | Layers | Hidden size | Attention heads |
| --- | ---: | ---: | ---: | ---: |
| S | 29,893,120 | 8 | 512 | 8 |
| M | 91,245,312 | 12 | 768 | 12 |

## Current model evaluation

Conversation scores use RL weights (2026-12-29). Tool scores use [dynamic tool distillation](docs/distillation.en.md) checkpoints (2026-12-31).

| Task | Atman S | Atman M |
| --- | ---: | ---: |
| Field extraction and JSON, exact match | 564/600 | 575/600 |
| Short answers, correct and ended naturally | 10/24 | 17/24 |
| Locker and receipt numbers, exact match | 5/12 | 7/12 |
| Chinese multitask questions with reference answers, exact match | 13/47 | 15/47 |
| Correct turns in multi-turn dialogues | 109/427 | 201/427 |
| Dialogues where every answer was correct and ended naturally | 2/160 | 34/160 |
| Successful end-to-end autonomous tool tasks | 18/32 | 27/32 |
| Unseen tools, exact name and arguments on the first call | 35/122 | 42/122 |

Structured extraction is the strongest area. M tracks follow-ups better. Time zones, argument selection and multi-step tool calls remain unreliable.

Unseen-tool questions come from Chinese Glaive and are scored offline without calling external services. [Evaluation methodology](docs/sft.en.md#evaluation)

## Training

With Python 3.12, run `python -m pip install -r requirements.txt` once from the project root. Before your first run, [prepare the data and tokenizer](docs/pretraining.en.md).

These commands train a new model from scratch. The example uses M on two GPUs. Use `s` for S, or `both` to train S then M in any training script. Wait for each background stage to finish before running the next command.

```bash
bash scripts/pretrain.sh m 0,1
bash scripts/download_data.sh --sft
bash scripts/sft.sh m 0,1
bash scripts/rl.sh prepare
bash scripts/rl.sh m 0,1
```

One SFT run uses both general and task-specific data. The M workflow above starts reinforcement learning directly from the SFT `best.pt` and scores online samples across nine tasks. [Training and data terms](docs/sft.en.md#reinforcement-learning)

Run `bash scripts/agent_web.sh` and choose an S or M RL or distilled model in Agent mode. Add `--distilled-tools` to use distilled weights for `/auto` while chatting with RL. See the [Agent guide](docs/agents.en.md).

## Guides

- [Model training and agent roadmap](docs/roadmap.en.md)
- [Agent benchmark: commands and results](docs/agents.en.md#agent-benchmark)
- [Tool-use distillation: data, verification and training](docs/distillation.en.md)
- [Installation, data preparation, and pretraining](docs/pretraining.en.md)
- [Instruction tuning, preference optimization, and evaluation](docs/sft.en.md)
- [Multitask data sources and how to rebuild the dataset](docs/sft_sources.en.md)
