# Atman · 中文小型语言模型

中文 · [English](README.en.md)

Atman 用 PyTorch 从零训练中文语言模型。基座模型用于文本续写，经过指令微调的模型可在浏览器中进行多轮对话。

S 和 M 共用 8,192 词元的词表和 512 token 的训练窗口，训练流程相同。

**分词与编码 → 预训练 → SFT → DPO → 强化学习 → 可选领域微调**

| 模型 | 参数量 | 层数 | 隐藏维度 | 注意力头 |
| --- | ---: | ---: | ---: | ---: |
| S | 29,893,120 | 8 | 512 | 8 |
| M | 91,245,312 | 12 | 768 | 12 |

## 训练

以下命令用于训练新模型。示例使用 M 和双卡，S 使用 `s`。四个训练脚本都可用 `both` 依次训练 S 和 M。每个后台阶段完成后再运行下一条。

```bash
bash scripts/pretrain.sh m 0,1
bash scripts/sft.sh m 0,1
bash scripts/dpo.sh prepare
bash scripts/dpo.sh m 0,1
bash scripts/rl.sh prepare
bash scripts/rl.sh m 0,1
```

SFT 在同一次训练中使用通用和专项数据。DPO 读取 SFT 的 `best.pt`，强化学习读取 DPO 的 `best.pt`，根据可复算的答案给在线采样评分。

工具调用属于推理阶段。`src/agents/` 提供计算器示例，后续的 MCP 接入也放在这里。

## 使用指南

- [安装、数据准备与预训练](docs/pretraining.md)
- [指令微调、偏好优化与评测](docs/sft.md)
- [专项语料来源与重建](docs/sft_sources.md)
- [导出模型与浏览器试用](docs/sft.md)
