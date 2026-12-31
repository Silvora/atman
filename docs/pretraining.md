# 从语料训练基座模型

中文 · [English](pretraining.en.md) · [项目首页](../README.md)

Atman 用因果语言建模训练 S 和 M。模型读取一段文本，逐位置预测下一个 token。两种规格共用分词器和编码语料，从各自的随机初始权重开始训练。下文命令均在仓库根目录执行。

## 安装环境

项目在 Python 3.12 上验证。已有 `atman` 环境时可跳过第一行。GPU 训练需要与设备匹配的 CUDA 版 PyTorch。

```bash
conda create -n atman python=3.12 -y
conda activate atman
python -m pip install -r requirements.txt
```

要在下载语料前验证模型，可以在 CPU 上运行 `python -m unittest discover -s tests -p 'test_model.py'`。

## 1. 下载语料

在已安装项目依赖的 Python 环境中运行以下命令。下载脚本需要 Bash、curl 和 SHA-256 校验工具。

```bash
bash scripts/download_data.sh
```

[下载脚本](../scripts/download_data.sh)逐个校验文件大小和 SHA-256，再进行跨库排重与评测题隔离。首次下载约 14.9 GB，另需为索引、清洗数据库、编码和检查点预留空间。重跑可续传，审核输入、规则和产物都未变化时复用已有增量。

| 来源 | 用法 |
| --- | --- |
| [TinyBrain mini](https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset/files) | 主库优先，剔除命中留出题的行，规范化重复只留首篇。 |
| [CMID](https://huggingface.co/datasets/Mxode/CMID-Chinese_Math_Instruct_Dataset) | 中文数学题与解答，过滤依赖缺图、公式格式异常和可检测的简单算术错误。 |
| [LogiQA](https://github.com/lgw863/LogiQA-dataset) | 只纳入中文训练集，验证和测试题面仅用于排除。 |
| [Chinese Cosmopedia](https://www.modelscope.cn/datasets/opencsg/Chinese-Cosmopedia/files) | 取 00000–00002 分片中评分至少 0.84 的教材式合成文本。理工科普分类按关键词估计。 |

审核结果写入 `data/processed/pretrain_zh/` 下的 `supplement.parquet` 和 `report.json`。检查规范化正文、题干、长题换数字模板及重复长句。项目评测、TinyBrain 留出与评测、LogiQA 验证和测试、APE210K 验证题面参与排除，规范化后至少 16 字符的题面也检查正文包含关系。规则可能漏掉改写、事实错误和推理错误，只复算孤立的简单数字等式。各来源许可不同，再分发前应核对上游条款。

## 2. 训练分词器并编码

```bash
bash scripts/train_tokenizer.sh
```

这是后台命令。跟随它打印的 `tail -f` 命令查看进度，等日志出现“分词完成”再启动预训练。清洗、划分和词表参数均来自同一份配置。[分词配置](../configs/tokenizer.json)

1. 统一换行、去首尾空白、过滤空文档和超长文档，剔除含保留标记的正文，对规范化后完全相同的文档去重。
2. 按文档 SHA-256 稳定划分训练、验证和测试集，目标比例为 98%、1%、1%。
3. 按文档 SHA-256 顺序从全体训练文档稳定抽取最多 100 MB 的 UTF-8 文本训练 byte-level BPE，生成包含特殊标记的 8,192 项词表。
4. 在每篇文档首尾加入 BOS 和 EOS，按集合拼接成连续 token 流，写入小端 uint16 文件。

| 产物 | 内容 |
| --- | --- |
| `data/processed/pretrain/` | 清洗后的文档数据库和处理报告 |
| `outputs/tokenizer/tokenizer.json` | 编码和推理共用的分词器 |
| `data/tokenized/pretrain/` | `train.bin`、`validation.bin`、`test.bin` 及记录数量与指纹的 `manifest.json` |

S 和 M 共用词表和编码。重跑会覆盖 `outputs/logs/tokenizer.log` 并重新构建语料。新文件全部生成后才替换上表中的同名文件，构建期间需要额外的临时空间。

## 3. 选择模型并训练

| 模型 | 层数 | 隐藏维度 | 前馈维度 | 注意力头 | 参数量 | 训练窗口 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 8 | 512 | 1,408 | 8 | 29,893,120 | 1,024 token |
| M | 12 | 768 | 2,048 | 12 | 91,245,312 | 1,024 token |

两个模型都使用多头因果自注意力、RoPE、RMSNorm 和 SwiGLU。输入词嵌入与输出投影共享权重，表中只计一次。[模型实现](../src/model/transformer.py) · [模型规格](../src/model/config.py) · [预训练配置](../configs/pretrain.json)

选择模型规格后，用同一个脚本启动训练。下面以 S 为例，训练 M 时把 `MODEL=s` 换成 `MODEL=m`。脚本使用当前环境的 CUDA 版 PyTorch，多卡通过单机 DDP 训练同一个模型。

```bash
MODEL=s
bash scripts/pretrain.sh "$MODEL" 0,1
```

只用一张卡时把 `0,1` 换为卡号，如 `0`。若要在同一组 GPU 上先训练 S，再训练 M，运行 `bash scripts/pretrain.sh both 0,1`。

每次运行都从第 0 步、随机初始化的权重开始，轮数由所选模型配置中的 `epochs` 决定。默认是 2。设为 3 后，本次运行会完整训练三轮。每次参数更新最多使用 8 个窗口（`batch_size=4` × `gradient_accumulation=2`），即 8,192 个目标 token。训练器先选全局窗口，再分给各卡。AdamW 学习率经 1% 预热升至 `3e-4`，随后余弦衰减至 `3e-5`。[训练循环](../src/pretraining/training.py)

脚本返回后台 PID 和查看日志的命令。详细指标写入 `outputs/logs/pretrain_s/` 或 `outputs/logs/pretrain_m/` 的 JSONL。两轮计划在起点和总进度 10%、25%、50%、75%、100% 写入 `latest.pt`，每 10,000 步另做一次验证，使用 256 个窗口，共 262,144 个目标 token。

| 检查点 | 用途 |
| --- | --- |
| `outputs/checkpoints/pretrain_{s,m}/latest.pt` | 本次训练最近一次保存的模型和步数 |
| 同目录的 `best.pt` | 保存点中验证损失最低的模型权重，供续写和通用 SFT 加载 |

运行 `kill PID` 可停止训练。后台日志按启动参数写入 `outputs/logs/pretrain_s.log`、`pretrain_m.log` 或 `pretrain_both.log`。每个模型的检查点和指标文件直接写入固定目录，例如 `outputs/checkpoints/pretrain_s/` 和 `outputs/logs/pretrain_s/pretrain_s.jsonl`。重跑会覆盖同名日志和检查点，需要保留的文件请提前备份。

## 4. 检查续写和验证结果

```bash
bash scripts/generate.sh "$MODEL" --prompt "春天到了，" --max-new-tokens 64
```

省略 `--prompt` 会进入交互续写。每次输入作为独立的文本开头，生成到 EOS 或达到 token 上限即停止。需要训练对话角色和指令回答时，接下来进行指令微调。[SFT 指南](sft.md)

下表记录补充数据之前 512 token 窗口的两轮历史结果。旧版编码的语料含 5,622,394,206 个训练 token，两种规格均更新了 1,372,656 步。每次验证从验证集等间距取 40 个窗口（20,480 个目标 token），用交叉熵及其指数 PPL 衡量文本预测。

| 模型 | 验证损失 | 验证 PPL |
| --- | ---: | ---: |
| S | 2.7975 | 16.40 |
| M | 2.5396 | 12.67 |
