# Atman · Small Chinese Language Models

[中文](README.md) · English

Atman trains Chinese language models from scratch in PyTorch. The base models continue text prompts. After instruction tuning, they can hold multi-turn conversations in the browser.

S and M share an 8,192-token vocabulary, a 512-token training window, and the same training workflow.

**Tokenization and encoding → pretraining → general SFT → multitask SFT → DPO → evaluation**

| Model | Parameters | Layers | Hidden size | Attention heads |
| --- | ---: | ---: | ---: | ---: |
| S | 29,893,120 | 8 | 512 | 8 |
| M | 91,245,312 | 12 | 768 | 12 |

## Guides

- [Installation, data preparation, and pretraining](docs/pretraining.en.md)
- [Instruction tuning, preference optimization, and evaluation](docs/sft.en.md)
- [Multitask data sources and how to rebuild the dataset](docs/sft_sources.en.md)
- [Export models and try them in the browser](docs/sft.en.md#browser-chat)
