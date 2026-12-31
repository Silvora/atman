# Atman · 中文小型语言模型

中文 · [English](README.en.md)

Atman 是用 PyTorch 从零训练的中文小型语言模型，支持文本续写和指令问答。

S 和 M 共用 8,192 词元的词表和 1,024 token 的预训练窗口，训练流程相同。

**分词与编码 → 预训练 → SFT → 可选 DPO → 强化学习 → 可选工具蒸馏**

| 模型 | 参数量 | 层数 | 隐藏维度 | 注意力头 |
| --- | ---: | ---: | ---: | ---: |
| S | 29,893,120 | 8 | 512 | 8 |
| M | 91,245,312 | 12 | 768 | 12 |

## 当前模型评测

普通任务使用 RL 权重（2026-12-29），工具任务使用[动态工具蒸馏权重](docs/distillation.md)（2026-12-31），分别计分。

| 任务 | Atman S | Atman M |
| --- | ---: | ---: |
| 结构化提取与 JSON，严格匹配 | 564/600 | 575/600 |
| 短答指令，答对且主动结束 | 10/24 | 17/24 |
| 柜号与凭条序号，严格匹配 | 5/12 | 7/12 |
| 中文多任务客观题，严格匹配 | 13/47 | 15/47 |
| 多轮对话，答对的轮次 | 109/427 | 201/427 |
| 多轮对话，每轮均答对且主动结束 | 2/160 | 34/160 |
| 自主工具调用，完整任务成功 | 18/32 | 27/32 |
| 未见工具，首次调用工具名和参数均正确 | 35/122 | 42/122 |

两款模型的结构化提取表现较好，M 在多轮跟踪上更稳定。跨时区、复杂提参和多步工具调用仍不可靠。

未见工具题来自中文 Glaive，仅离线评分，不调用外部服务。 [评测方法](docs/sft.md#评测)

## 训练

使用 Python 3.12，在项目根目录执行一次 `python -m pip install -r requirements.txt`。首次训练请先完成[数据准备与分词](docs/pretraining.md)。

以下命令用于训练新模型。示例使用 M 和双卡，S 使用 `s`。训练脚本都可用 `both` 依次训练 S 和 M。每个后台阶段完成后再运行下一条。

```bash
bash scripts/pretrain.sh m 0,1
bash scripts/download_data.sh --sft
bash scripts/sft.sh m 0,1
bash scripts/rl.sh prepare
bash scripts/rl.sh m 0,1
```

SFT 在同一次训练中使用通用和专项数据。上面的 M 流程从 SFT 的 `best.pt` 直接进入强化学习，按九类任务的答案给在线采样评分。[训练与数据使用说明](docs/sft.md#强化学习)

运行 `bash scripts/agent_web.sh`，在 Agent 中选择 S 或 M 的强化学习或蒸馏模型。加上 `--distilled-tools`，可在用 RL 对话时让蒸馏模型负责 `/auto`。详见 [Agent 使用与架构](docs/agents.md)。

## 使用指南

- [模型训练与智能体开发路线](docs/roadmap.md)
- [Agent Benchmark：运行命令与评测结果](docs/agents.md#agent-benchmark)
- [工具调用蒸馏：数据、校验与训练](docs/distillation.md)
- [安装、数据准备与预训练](docs/pretraining.md)
- [指令微调、偏好优化与评测](docs/sft.md)
- [专项语料来源与重建](docs/sft_sources.md)
