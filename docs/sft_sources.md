# 多任务 SFT 语料

中文 · [English](sft_sources.en.md)

S 和 M 共用这份专项 SFT 语料，只需构建一次。语料取自六个公开来源，包含中文指令和多轮对话。构建程序选取上游问答，映射为统一的对话角色，并保留来源文件中的位置。训练程序把生成的 Parquet 与通用 SFT 缓存混合采样。[训练步骤](sft.md)

## 下载和构建

从仓库根目录执行。准备时需要预训练生成的 `outputs/tokenizer/tokenizer.json`。下载清单共 8 个文件，约 17.57 GB，另外需要磁盘空间保存 MiniMind 清洗后的训练集和最终 Parquet。下载脚本会校验字节数和 SHA-256，已有完整文件可直接复用。[固定版本、下载地址和校验值](../scripts/download_data.sh)

```bash
bash scripts/download_data.sh --sft
python -m src.alignment.prepare_minimind
python -m src.alignment.multitask_data
```

1. 下载器将六个来源保存到 `data/raw/`。TinyBrain 另有两份用于排除评测提示的数据，分别为 `sft_heldout.parquet` 和 `eval_tasks.parquet`。
2. 清洗程序从 `data/raw/sft_t2t.jsonl` 生成 `data/processed/minimind/train.jsonl`。固定随机种子为 42，保留训练划分，约占有效对话的 98%。存于仓库中的索引按这个文件的字节偏移读取已筛选的问答。已有同一训练划分时，可以用 `python -m src.alignment.multitask_data --train /path/to/train.jsonl` 指向它。[样本索引](../data/curated/minimind_train_offsets.jsonl)
3. 构建器按规范化的用户对话历史去重，排除通用 SFT 验证提示、TinyBrain 留出提示及仓库 40 题简测中命中的用户消息。保留能在 512 token 窗口内放下完整上下文和答案的记录，写入 `data/raw/sft_multitask_zh.parquet`。每条含 `messages`、`task`、`source`、`source_ref` 四列。[筛选实现](../src/alignment/multitask_expand.py)

## 来源和使用条件

| 来源 | 本地原始文件 | 使用内容与上游说明 |
| --- | --- | --- |
| TinyBrain | `sft_small.parquet` | 通用 SFT 对话及专项训练分区候选。原始 Parquet 逐条保存 `source` 和 `license`。[数据集](https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset) |
| MiniMind | `sft_t2t.jsonl` | 中文问答和多轮对话。数据卡列有 Apache-2.0 与 CC BY-NC 2.0，具体样本沿用上游条款。[数据卡](https://huggingface.co/datasets/jingyaogong/minimind_dataset) |
| BELLE | `belle_train_2m_cn.jsonl` | 中文指令及回答。ModelScope 数据说明将数据及其衍生物限定为研究用途，Hugging Face 数据卡另标 GPL-3.0。[发布说明](https://www.modelscope.cn/datasets/AI-ModelScope/train_2M_CN/resolve/cca8f4f8f85ff4cc0e25bc44c84af0ab9d16e74d/README.md) · [作者数据卡](https://huggingface.co/datasets/BelleGroup/train_2M_CN) |
| Firefly | `firefly-train-1.1M.jsonl` | 从多项中文任务读取 `input` 和 `target`，原始记录的 `kind` 标明上游任务。具体使用条件需结合来源核对。[数据卡](https://huggingface.co/datasets/YeungNLP/firefly-train-1.1M) · [项目说明](https://github.com/yangjianxin1/Firefly) |
| XDailyDialog | `xdailydialog_zh_train.txt` | Liu 等人发布的 DailyDialog 中文人工翻译训练集。从对话开头截取完整轮次，并映射对话角色。作者注明语料沿用 CC BY-NC-SA 4.0。[论文与作者](https://aclanthology.org/2023.acl-long.684/) · [作者许可说明](https://github.com/liuzeming01/XDailyDialog/tree/6e7ecf54c9f169215b4b8c18995c7aac74117127#8-license) |
| CrossWOZ | `crosswoz_train.zip` | 中文任务型对话，包含对上一轮信息的查询和修正。取自作者的训练划分，仓库附 Apache-2.0 许可证。[训练数据目录](https://github.com/thu-coai/CrossWOZ/tree/df82c9fdff91b9b130f2d6b89110d3870ba6260e/data/crosswoz) · [许可证](https://github.com/thu-coai/CrossWOZ/blob/df82c9fdff91b9b130f2d6b89110d3870ba6260e/LICENSE) |

## 任务分布和原文回查

使用上述版本、项目分词器和 10,000 条分类上限的一次构建产生了 129,793 条对话。两端的类别相差较大，下表可用于解释分项评测结果。任务标签由筛选规则生成，答案沿用原始数据。每次构建的实际条数、来源占比与答案 token 长度统计写入 Parquet 元数据的 `multitask_manifest` 字段。

| 任务 | 条数 | 任务 | 条数 |
| --- | ---: | --- | ---: |
| 信息分类 | 10,000 | 知识解释 | 7,617 |
| 信息摘要 | 10,000 | 实用建议 | 5,393 |
| 写作与表达 | 10,000 | 日常交流 | 4,310 |
| 基础算术 | 10,000 | 号码提取 | 1,126 |
| 多轮交流 | 10,000 | 礼貌改写 | 608 |
| 字段提取 | 10,000 | 多轮记忆 | 265 |
| 摘要与标题 | 10,000 | 通知写作 | 180 |
| 改写润色 | 10,000 | 顺序读取 | 176 |
| 翻译 | 10,000 | JSON 结构化 | 76 |
| 阅读理解 | 10,000 | 多轮修改 | 70 |
| 其他中文问答 | 9,909 | 信息更新与实体辨别 | 63 |

拿到一条样本后，先看 `source`，再根据 `source_ref` 找到原文。

- `minimind`、`belle_train_2m_cn` 和 `firefly` 记录 JSONL 的字节偏移。用二进制模式打开文件，执行 `seek(int(source_ref))` 和 `readline()` 即可定位原记录。MiniMind 的偏移指向清洗后的训练划分，`minimind_daily` 则标注行号和助手轮次。
- `tinybrain_sft_train` 记录 Parquet 行号（从 1 开始）、上游来源和许可标签。
- `xdailydialog_zh` 记录上游文件名、行号和对话范围。`crosswoz` 记录对话 ID 和从 0 开始的目标回复索引。
