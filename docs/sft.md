# 指令微调、偏好优化与评测

中文 · [English](sft.en.md) · [项目首页](../README.md)

以下流程用于训练新模型。M 使用 `MODEL=m`，S 使用 `MODEL=s`。各阶段的起始权重由对应配置指定。[预训练指南](pretraining.md)

| 阶段 | 起始权重 | 训练目标 |
| --- | --- | --- |
| 预训练 | 随机权重 | 预测下一个 token |
| SFT | `pretrain_{size}/best.pt` | 同一次训练完成通用指令和专项对话监督 |
| 可选 DPO | `sft_{size}/best.pt` | 用成对答案学习偏好 |
| 强化学习 | SFT 或 DPO 的 `best.pt`，按配置选择 | 在线采样，按公开标注或精确计算奖励答对且主动结束的回复 |
| 可选领域微调 | 已对齐权重 | 根据具体场景调整模型，可采用 LoRA。训练入口待实现 |

先下载固定版本的语料，对应规格的预训练完成后再启动 SFT。

```bash
MODEL=m
bash scripts/download_data.sh --sft
bash scripts/download_data.sh --dpo
bash scripts/sft.sh "$MODEL" 0,1
```

等待 SFT 完成。可选的采集命令会记录当前模型自然结束的错答，未采集时直接用公开数据构建。

```bash
# bash scripts/dpo.sh collect "$MODEL" cuda
bash scripts/dpo.sh prepare
bash scripts/dpo.sh check "$MODEL" 0,1
bash scripts/dpo.sh "$MODEL" 0,1
```

S 和 M 共用一份偏好数据。MiniMind 和 COIG-P 提供原始偏好排序。其他样本从公开训练标注派生，用原题干扰选项、另一实体的属性、误抄的操作数或重复答案构造负例。清单区分这些负例、上游偏好和实测错答。

十类目标损失占比为多轮上下文 20%，数学计算和知识问答各 15%，逻辑推理、指令遵循和阅读理解各 10%，简洁与主动结束 8%，澄清和结构化输出各 5%，日常交流 2%。去重后按类别调整损失，不复制样本。单对权重上限为平均值的 3 倍，实际占比可能偏离目标。来源、过滤原因、数量和指纹见 `data/processed/dpo_shared/manifest.json`。验证集覆盖留出的结构化记录和上游偏好，能力变化另用独立题集判断。

DPO 验证损失用于选检查点。验证集以结构化任务为主，可能缺少数学、逻辑等整类题目。判断能力变化时，要用同一批独立题目比较 SFT 和 DPO。部分偏好训练题复用了 SFT 或预训练材料，不能用于证明泛化效果。阅读题取同段另一题的标注作干扰项，仍可能存在歧义。

SFT 用同一个优化器训练通用与专项批次。SFT 和 DPO 各有一份配置，脚本按 `s` 或 `m` 读取对应参数。SFT 的 `epochs` 按专项样本的遍历次数计算，通用样本按批次比例穿插。DPO 的 `epochs` 按偏好数据计。[SFT 配置](../configs/sft.json) · [DPO 配置](../configs/dpo.json) · [SFT 语料来源](sft_sources.md)

DPO 的策略模型和冻结参考模型均从 SFT 权重初始化。后台阶段完成后再运行下一阶段。使用单卡时填一个 GPU 编号。

训练日志固定写入 `outputs/logs/<阶段>_<规格>.log`，如 `sft_m.log`、`dpo_s.log` 和 `rl_both.log`。使用 `both` 时两种规格共用一份控制台日志，检查点仍按规格分别保存。重跑会覆盖同名日志和检查点。

训练 M 时，脚本读取 `outputs/checkpoints/pretrain_m/best.pt`，在验证时更新 `outputs/checkpoints/sft_m/best.pt`。S 和 M 的 DPO 使用 `dpo_shared`。

每个阶段在启动前固定数据、目标和训练预算。阶段完成后用留出题评测并交接权重。领域微调用于有明确需求的定制任务。

[MiniMind 后训练](https://github.com/jingyaogong/minimind) · [TinyBrain 在线强化学习](https://github.com/logitcai/tinybrain) · [How to Train Your GPT 微调指南](https://github.com/l0K1ngg/how-to-train-your-gpt-zh/tree/main/fine-tuning)

## 强化学习

```bash
bash scripts/rl.sh prepare
bash scripts/rl.sh check "$MODEL" 0,1
bash scripts/rl.sh "$MODEL" 0,1
```

S 和 M 从各自的 SFT `best.pt` 开始，共用 `data/processed/rl/` 下的训练集和验证集。首次执行 `prepare` 会按[下载清单](../scripts/download_data.sh)校验文件。每条样本的 `source_ref` 指向原文件和从 1 开始的行号，压缩包还包含成员名，C3 额外记录题号。各来源的筛选计数、文件指纹和分区数量见 `manifest.json`。

| 任务 | 训练数据及处理 |
| --- | --- |
| 基础算术、数字比较 | [DeepMind Mathematics](https://github.com/google-deepmind/mathematics_dataset) 的[预生成训练分区](https://huggingface.co/datasets/deepmind/math_dataset)。将可识别的两数题转成中文格式，按原操作数复算并核对标注。 |
| 简单应用题 | [Calc-ape210k](https://huggingface.co/datasets/MU-NLPC/Calc-ape210k) 原始训练划分中的中文题。保留一至两步、数字匹配、能精确复算的整数答案。 |
| 逻辑推理 | [OCNLI](https://github.com/CLUEbenchmark/OCNLI) 至少四人一致的推断标签，以及 [CLUE WSC](https://github.com/CLUEbenchmark/CLUE) 的指代判断。 |
| 信息提取、JSON 结构化 | [人民日报 NER](https://huggingface.co/datasets/peoples-daily-ner/peoples_daily_ner) 和 [ULNER](https://github.com/Xu-913/ULNER)。核对原文位置，单实体摘录，多实体按标注输出数组。 |
| 阅读理解、多轮对话理解 | [C3](https://github.com/nlpdata/c3) 的文章和对话选择题。保留原对话历史，只对最后的选项字母评分。 |
| 指令遵循 | [ChnSentiCorp](https://huggingface.co/datasets/seamew/ChnSentiCorp) 的正负面标签，只覆盖按要求输出分类标签。 |

仅使用训练分区。按文章、对话、前提、应用题数字模板或同类算术的操作数对分组，约 10% 留作验证。检查 SFT、本地评测及已存在的 DPO 数据。有预训练原文时，还检查至少 12 字符的完整材料是否原样出现。上述规则无法识别所有同义改写或上游标注错误。

当前组合供非商业研究使用。[C3 使用条款](https://github.com/nlpdata/c3/blob/master/license.txt)限定非商业研究，[OCNLI](https://github.com/CLUEbenchmark/OCNLI#license) 采用 CC BY-NC 2.0。部分来源未明确数据许可，发布权重或另作他用前请逐项核对。

[默认配置](../configs/rl.json)遍历训练集一轮，每步 4 题，每题采样 6 个回答。数值按精确值比较，JSON 检查字段、类型和数组内容，其余答案严格匹配。答对并主动结束得 1 分，其余得 0 分。每类固定抽 32 道验证题，按答对且主动结束的总数选择 `best.pt`。日志中的非同分组比例表示同一题的采样结果中既有得分也有零分的比例。

## 评测

每次更新首页成绩时，用最近一次训练完成后按验证集选出的 `best.pt` 在同一套题集上重测。

对话评测使用贪心解码，每轮最多生成 128 个新 token。中文多任务分数合计两份题集的 47 道客观题，开放题保留原文供人工复核。结构化任务按字符串或 JSON 值严格匹配。多轮题使用模型上一轮的实际回复，整段通过要求每轮答对且主动结束。首页历史数学成绩使用旧版 Ape210K 验证集，其中 256 题用于挑选 `best.pt`，其余 127 题另行汇总。每题最多生成 48 个新 token，按数值匹配计分。[22 类留出题](../data/eval/multitask_22_zh.jsonl) · [补充多任务题](../data/eval/multitask_zh.jsonl)

用以下命令从当前强化学习检查点重测 66 道中文题。完整报告保存在本地的 `outputs/experiments/rl_m.json`。

```bash
MODEL=m
RESULT_DIR=$(mktemp -d)
python -m src.benchmarks.model \
  --checkpoint "outputs/checkpoints/rl_${MODEL}/best.pt" \
  --suite data/eval/multitask_22_zh.jsonl \
  --device cuda \
  --output "$RESULT_DIR/rl_${MODEL}.json"
```

用同一份题集比较 DPO 前后的回答时，运行以下命令。

```bash
python -m src.benchmarks.model \
  --checkpoint "outputs/checkpoints/sft_${MODEL}/best.pt" \
  --suite data/eval/multitask_22_zh.jsonl \
  --device cuda \
  --output "outputs/experiments/sft_${MODEL}.json"

bash scripts/dpo.sh eval "$MODEL" 0
```

每个阶段和模型规格各保留一份报告。M 的默认路径为 `outputs/experiments/sft_m.json` 和 `outputs/experiments/dpo_m.json`。重测会覆盖对应报告。每份报告包含检查点步数、严格答对数、答对且主动结束数和逐题回答。

### M 历次 DPO 对比

下列路径记录历史评测使用的检查点位置。重训后可通过逐题结果中的步数和指纹核对历史记录。

早期实验的检查点与数据记录见下表。

| 实验 | 数据目录（位于 `data/processed/`） | 完成训练轮数 | 用于对比的检查点（位于 `outputs/checkpoints/`） |
| --- | --- | ---: | --- |
| DPO 实验 1 · 扩充偏好 | `dpo_expanded/` | 3 | `dpo_m/best.pt`，第 15,138 步 |
| DPO 实验 2 · 短答 | `dpo_short/` | 1 | `dpo_m_short/best.pt`，第 3,298 步 |
| DPO 实验 3 · 多轮 | `dpo_short_multiturn/` | 1 | `dpo_m_multiturn/best.pt`，第 4,711 步 |
| DPO 实验 4 · 多字段与编号 | `dpo_short_field_updates/` | 1 | `dpo_m_field_updates/best.pt`，第 6,115 步 |

对比沿用相同题集、贪心解码和 128 token 上限，包含 66 题集、40 题集、24 道字段与多轮题及 12 道寄存票题。记录严格答对且主动结束的题数，并单独统计主动结束、多字段 JSON 和柜号提取。另跑 512 token 时，注明上限并记录结果差异。

下表为 M 的两个 SFT 基线。主动结束指在上限内生成结束标记。

| 评测 | 通用 SFT M | 多任务专项 SFT M |
| --- | ---: | ---: |
| 66 题中客观题严格答对 | 0/27 | 8/27 |
| 66 题中主动结束 | 5/66 | 54/66 |
| 40 题中客观题严格答对 | 0/20 | 3/20 |
| 40 题中主动结束 | 6/40 | 31/40 |

## 公开后训练语料

共享专项数据读取 `data/processed/sft_specialty/train.parquet`。历史批次复核后追加 20,780 条。MiniMind 提供 15,811 条经算式复核的数学题。TinyBrain 的强化学习数据提供 4,958 条诗词填空和 11 条由 CMRC2018 训练分区交叉验证的短摘录题。阅读题按原始问题去掉与现有 CMRC 样本的重复，评测隔离额外比对文章和诗词作品。审阅发现 TinyBrain SFT Medium 的开放问答存在答非所问等问题，已从补充集移除。新增样本保留上游行号，完整对话限 512 token。同目录的 `manifest.json` 记录计数和文件指纹。 [MiniMind 数据](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/312afb4f76391145c6902f765bb51691c09a12f5) · [TinyBrain 数据](https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset) · [CMRC2018](https://github.com/ymcui/cmrc2018)

## 多轮训练与评测

训练补充取自学校目录和零售客服对话。学校目录提供真实字段值，填表更正是构造的任务。评测使用停车场和图书馆的独立来源快照，每道题使用一个不同的原始实体。每一轮生成都使用模型自己的前轮回复。 [学校目录](https://data.gov.hk/sc-data/dataset/hk-edb-schinfo-school-location-and-information/resource/ac24fc01-d0ed-4cf5-b100-b85cb4aced8f) · [零售客服对话](https://aclanthology.org/2024.sigdial-1.25/) · [停车场资料](https://data.gov.hk/en-data/dataset/hk-td-tis_5-real-time-parking-vacancy-data/resource/c3164192-ff93-4538-9643-e9b7cd4abef6) · [图书馆快照](https://www.hkpl.gov.hk/en/common/others/gov-data/data-dictionaries/Data_Dictionary_for_AOC_EN_v1.0.pdf)

构建器将合格记录加入共享 SFT 语料，独立评测对话保存在 `data/processed/sft_dialogues/evaluation.jsonl`。

## 浏览器对话

从源码包开始时，先在仓库根目录安装导出依赖，再导出已有的 `best.pt`。以下命令按 `MODEL` 选择 S 或 M，导出文件写入 `web/models/`。已导出的模型可以直接打开网页使用。

```bash
python -m pip install -r requirements.txt
bash scripts/export_web.sh "$MODEL" --stage pretrain
bash scripts/export_web.sh "$MODEL" --stage sft
bash scripts/export_web.sh "$MODEL" --stage rl
bash scripts/export_web.sh "$MODEL" --stage distill
```

```bash
cd web
serve .
```

打开终端显示的网址。关闭 Agent 后，在模型列表中选择蒸馏、强化学习或 SFT 模型进行对话，选择预训练基座进行文本续写。本地模式不执行工具。只需导出已有权重且尚未导出的阶段。

选择模型后，浏览器自动读取 ONNX 权重并初始化 WebAssembly 推理。切回本页已加载的模型时会直接复用推理会话。浏览器支持站点缓存时，刷新后可复用缓存的权重，推理会话会重新初始化。
