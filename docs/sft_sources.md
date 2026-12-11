# 多任务 SFT 语料

中文 · [English](sft_sources.en.md)

S 和 M 共用覆盖 22 类任务的基础专项 SFT 语料。语料组合公开对话、人工问答和依据上游标注构造的摘录与状态查询。训练时，专项 Parquet 和通用 SFT 缓存混合采样。[训练步骤](sft.md)

## 下载和构建

在仓库根目录执行，使用预训练时生成的 `outputs/tokenizer/tokenizer.json`。下载脚本将原始文件放入 `data/raw/`，校验大小和 SHA-256，复用已校验的文件。[下载清单与固定版本](../scripts/download_data.sh)

首次构建先清洗 MiniMind。清洗器按种子 42 划分有效对话，约 98% 写入 `data/processed/minimind/train.jsonl`。已有同一固定版本的训练划分时可以复用，也可以用 `--train /path/to/train.jsonl` 指定位置。

```bash
bash scripts/download_data.sh --sft
python -m src.alignment.sources.minimind
python -m src.alignment.sft.multitask
```

成品为 `data/raw/sft_multitask_full_zh.parquet`。每条包含对话 `messages`、任务 `task`、来源 `source` 和原文定位 `source_ref`。构建器扫描下表固定版本的原始训练文件，每个任务和来源均无条数上限。[构建实现](../src/alignment/sft/build_multitask.py)

每个来源按任务定义提取独立实例。例如，一段日常对话可以提供多个有上下文的回复，一个有标注的槽值变更可以提供一道追忆题。同一事实的不同模板、重叠窗口和字段排列不会穷举。成品保留通过以下检查的样本。

- 训练对话以完整的一问一答结束。按训练分词器计算，整段对话连同起始、角色、结束标记最多 512 token，超长样本整条排除。
- 跨任务、跨来源按完整用户消息序列去重，保留第一条合格记录。比对前对文本做 Unicode NFKC 归一化、大小写折叠并移除标点和空白。
- 逐条检查提示是否命中通用 SFT 验证集、TinyBrain 留出文件以及 40 题和 66 题评测集。转换样本有原题或原始历史时也检查这些字段。该检查能检出归一化后相同的题面，语义相近的改写仍可能保留。[过滤规则](../src/alignment/sft/multitask.py) · [40 题](../data/eval/multitask_zh.jsonl) · [66 题](../data/eval/multitask_22_zh.jsonl)

## 来源和使用条件

| 来源 | 本地原始文件 | 使用内容与上游说明 |
| --- | --- | --- |
| TinyBrain | `sft_small.parquet` | 通用 SFT 对话及专项训练分区候选。原始 Parquet 逐条保存 `source` 和 `license`。[数据集](https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset) |
| MiniMind | `sft_t2t.jsonl` | 中文问答和多轮对话。数据卡列有 Apache-2.0 与 CC BY-NC 2.0，具体样本沿用上游条款。[数据卡](https://huggingface.co/datasets/jingyaogong/minimind_dataset) |
| BELLE | `belle_train_2m_cn.jsonl` | 中文指令及回答。ModelScope 数据说明将数据及其衍生物限定为研究用途，Hugging Face 数据卡另标 GPL-3.0。[发布说明](https://www.modelscope.cn/datasets/AI-ModelScope/train_2M_CN/resolve/cca8f4f8f85ff4cc0e25bc44c84af0ab9d16e74d/README.md) · [作者数据卡](https://huggingface.co/datasets/BelleGroup/train_2M_CN) |
| Firefly | `firefly-train-1.1M.jsonl` | 从多项中文任务读取 `input` 和 `target`，原始记录的 `kind` 标明上游任务。分类题要求金标属于题面的选项，输出仅含所选标签。部分文本匹配题根据原题的“相同”判断补全两个选项。具体使用条件需结合来源核对。[数据卡](https://huggingface.co/datasets/YeungNLP/firefly-train-1.1M) · [项目说明](https://github.com/yangjianxin1/Firefly) |
| XDailyDialog | `xdailydialog_zh_train.txt` | Liu 等人发布的 DailyDialog 中文人工翻译训练集。以原始对话轮次为单位抽取用户与助手的对话或回复。作者注明语料沿用 CC BY-NC-SA 4.0。[论文与作者](https://aclanthology.org/2023.acl-long.684/) · [作者许可说明](https://github.com/liuzeming01/XDailyDialog/tree/6e7ecf54c9f169215b4b8c18995c7aac74117127#8-license) |
| CrossWOZ | `crosswoz_train.zip` | 中文任务型对话，使用作者训练划分。另从标注和服务方原话核对机构座机和连续实体名单，分别构造号码摘录和按正序或倒序取项任务。仓库附 Apache-2.0 许可证。[训练数据目录](https://github.com/thu-coai/CrossWOZ/tree/df82c9fdff91b9b130f2d6b89110d3870ba6260e/data/crosswoz) · [许可证](https://github.com/thu-coai/CrossWOZ/blob/df82c9fdff91b9b130f2d6b89110d3870ba6260e/LICENSE) |
| Math23K | `math23k_train.json` | 使用 SCNU203 镜像的原训练划分。仅收录用四则运算精确复算后与上游数字答案一致的原题，提示要求只写数值。镜像标注 MIT，原题文本的再分发授权需另行核实。[原论文](https://aclanthology.org/D17-1088/) · [镜像许可](https://github.com/SCNU203/Math23k/blob/b1135a5dddc77bcc30b4e8b021b25c68d6e15dea/LICENSE) |
| CLUENER2020 | `cluener_public.zip` | 根据训练集实体的字符区间核对原文，构造字段摘录或 JSON 数组、对象，名称按首次出现顺序去重。作者注明新闻原文来自 THUCTC 和新浪，发布说明未单列语料的再分发许可。[作者说明与标注规范](https://github.com/CLUEbenchmark/CLUENER2020/blob/2e8fccd1b8cde6b471fe440b9d766e920fb418ab/README.md) |
| CMRC 2018 | `cmrc2018_train.json` | 使用人工问题和训练集答案字符位置，截取包含答案的连续原文，输出原文短语或带“答案”字段的 JSON。作者发布许可为 CC BY-SA 4.0。[论文](https://aclanthology.org/D19-1600/) · [许可](https://github.com/ymcui/cmrc2018/blob/c0eb1b6ba219847457e6af3180da722bbeb656af/LICENCE) |
| RiSAWOZ | `risawoz_dst.zip` | 取官方状态追踪训练划分，保留 2–5 轮原对话，依据状态标注追加追问。记忆题取前轮用户明确说过的值，更新题要求旧值和新值均出现在所给历史，答案取最新值。作者指定数据许可为 CC BY-NC 4.0。[论文](https://aclanthology.org/2020.emnlp-main.67/) · [数据许可](https://github.com/terryqj0107/RiSAWOZ/tree/1e2d3be2b25a0540519db1664a172d85ddd62b29#data-license) |
| FCGEC | `fcgec_train_filtered.json` | 作者去除了与开发和测试同源的训练句。以编辑标注修正原稿，将具体修改要求放在对话历史或追问中。仓库附 Apache-2.0。 [来源与说明](https://github.com/xlxwalex/FCGEC/tree/851cfb043e9cca8bc2f866d46987e10b24b1b9d6/data) |
| LCQMC / BQ Corpus | `lcqmc.zip`, `bq_corpus.zip` | 中文等义问句及银行客服请求，仅用训练文件。改写目标取原话，输入取含义相近且礼貌程度有差异的标注对，或从礼貌原句去除客套成分。两份压缩包的 License.pdf 限非商业科研或教学。 [来源与说明](https://aclanthology.org/C18-1166/) · [BQ Corpus](https://aclanthology.org/D18-1536/) |
| DRCD | `drcd_train.json` | 保留繁体中文训练划分的原问、带上下文的原文和能按字符位置核对的原答。作者标注 CC BY-SA 3.0。 [来源与说明](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf) |
| NLPCC-KBQA | `nlpcc_kbqa.train` | 人工标注的问题与上游知识三元组对应，过滤冲突属性和占位答案。作者在说明中列有引用要求。 [来源与说明](https://github.com/nanduan/NLPCC-KBQA/tree/67977ca33fa628af67b41ae550aba6de002bedc5) |
| chinese-xinhua | `xinhua_idioms.json` | 从四字成语条目读取原释义，构造释义题。汇编仓库采用 MIT，条目原文的权利随来源。 [来源与说明](https://github.com/pwxcoo/chinese-xinhua/tree/fe6d6c2e8baa82187f4c96bbe042e43f96c05666) |
| Administrative-divisions-of-China | `cn_statistical_streets.csv` | 从 2023 年历史统计区划记录摘录名称与代码，保留前导零。汇编仓库列 WTFPL。 [来源与说明](https://github.com/modood/Administrative-divisions-of-China/tree/c49d495b40ac73eb1a66f6eeae5f8fd10696f035) |
| chinese-railway-gtfs | `cn_rail_lines.json` | 从铁路线路快照抽取站名与代码，供按材料抄录。发布方列 CC BY 4.0。 [来源与说明](https://github.com/wensimehrp/chinese-railway-gtfs/releases/tag/gtfs-20261124-112841) |
| TableQA | `tableqa_train_tables.jsonl`, `tableqa_train_questions.jsonl` | 抽取训练表格的连续行作顺序题，或保留上游提问和唯一匹配记录作实体查询。作者限学术使用、禁止商用及未经授权公开转发。 [来源与说明](https://github.com/ZhuiyiTechnology/TableQA/tree/46aff3e65ff5db1f90a4094a3c4c411f673b3a5c) |
| MSRA NER | `msra_ner_bio_train.txt` | 按训练集 BIO 人名、机构名、地名标注出题，保留原文与实体出现顺序。镜像未单列数据授权。 [来源与说明](https://github.com/yaleimeng/NER_corpus_chinese/tree/ddc7c5ada60a348907792495fd997d121d48949c/MSRA) |
| Macao SAR Government | `public_notice_records.jsonl` | 来自澳门特别行政区政府入口网站，取得日期 2026-12-08。摘录公开服务、报名与改道等历史通知，以原文段落形成目标。条款限非商业使用并要求注明来源和取得日期，第三方材料另有权利。 [来源与说明](https://www.gov.mo/en/terms-of-use/) · [Portal](https://www.gov.mo/zh-hans/news/) |
| Hong Kong LCSD | `public_notice_records.jsonl` | 香港康乐及文化事务署节目档案。将节目名、日程及适用的入场资料等公开字段排成通知，含繁体字。使用时保留来源和档案日期。 [来源与说明](https://data.gov.hk/en/terms-and-conditions) · [DATA.GOV.HK](https://data.gov.hk/en-data/dataset/hk-lcsd-event-event-cultural) |

## 任务分布和原文回查

各类实际入选条数、每个来源的贡献以及过滤原因计数保存在成品 Parquet 的 `multitask_manifest` 中。文末的命令可按任务逐行复核。

逐行核验成品共 **1,157,928 条，覆盖 22 类任务**。

| 任务 | 条数 | 任务 | 条数 |
| --- | ---: | --- | ---: |
| 信息分类 | 50,071 | 知识解释 | 71,723 |
| 信息摘要 | 37,052 | 实用建议 | 37,252 |
| 写作与表达 | 137,554 | 日常交流 | 33,895 |
| 基础算术 | 16,557 | 号码提取 | 48,211 |
| 多轮交流 | 151,622 | 礼貌改写 | 19,453 |
| 字段提取 | 10,091 | 多轮记忆 | 39,083 |
| 摘要与标题 | 146,119 | 通知写作 | 11,402 |
| 改写润色 | 131,539 | 顺序读取 | 41,128 |
| 翻译 | 85,846 | JSON结构化 | 10,103 |
| 阅读理解 | 25,139 | 多轮修改 | 19,779 |
| 其他中文问答 | 22,097 | 信息更新与实体辨别 | 12,212 |

拿到一条样本后，先看 `source`，再根据 `source_ref` 找到原文。

- `belle_train_2m_cn`、`firefly` 和 `firefly_classification` 保存 JSONL 文件的字节偏移。用二进制模式打开文件，执行 `seek(offset)` 和 `readline()` 即可读取原记录。
- `minimind` 指向清洗后的训练文件，保存纯数字字节偏移或 `byte:<offset>:turns:1-<end>`。后者取从第 1 条到第 `end` 条消息的完整前文和回复。`minimind_daily` 使用 `byte:<offset>:assistant:<n>` 指定原对话中的助手消息。
- `tinybrain_sft_train` 保存从 1 开始的 Parquet 行号、上游来源和许可标签，多轮前缀另附 `:turns:1-<end>`。
- `xdailydialog_zh` 记录上游文件名、行号和从第 1 条消息开始的范围。`xdaily_reply` 记录行号和从 0 开始的目标回复索引。`crosswoz` 记录对话 ID 和从 0 开始的目标回复索引。
- `math23k` 记录原题 ID，`cluener2020` 记录包内训练文件的行号（从 1 开始），`cmrc2018` 记录原问题 ID。
- `risawoz` 记录对话 ID、保留的轮次范围和领域字段，`crosswoz_lookup` 记录对话 ID 及服务方消息在原对话中的索引（从 0 开始）。`crosswoz_recall` 还记录对应领域。
- FCGEC 的定位包含上游 UUID 及参考编辑索引。BQ、LCQMC 的定位包含训练文件行号、问句侧和构建方式。RiSAWOZ 的 `risawoz_request_revision` 引用同一对话内前后两轮的槽值，再按追问要求替换旧稿中的一处文字。
- DRCD 用问题 ID，NLPCC 用三元组 ID，成语用词头。其余表格、区划和站点数据按原表和行号定位。澳门通知保存新闻稿网址，香港节目保存档案时间戳及节目 ID。

## 样本覆盖和核查

礼貌改写主要来自问句和服务请求，有些输入从原始礼貌问句中去掉了问候语或敬称。多轮修改主要覆盖依赖前文的局部编辑。通知写作包含香港节目安排、澳门报名和服务变更等历史档案。号码与日期以题中材料为准。开放问答、实用建议和写作沿用上游回答，可能包含病句或事实错误。[写作转换规则](../src/alignment/sources/writing.py)

从仓库根目录运行以下命令，核对实际行数与文件内清单。

```bash
python - <<'PYTHON'
import json
from collections import Counter
from pyarrow.parquet import ParquetFile

counts = Counter()
with ParquetFile("data/raw/sft_multitask_full_zh.parquet") as parquet:
    manifest = json.loads(parquet.metadata.metadata[b"multitask_manifest"])
    for batch in parquet.iter_batches(columns=["task"]):
        counts.update(batch.column(0).to_pylist())
    assert sum(counts.values()) == parquet.metadata.num_rows == manifest["rows"]
assert len(counts) == 22 and dict(counts) == manifest["counts"]
for task, rows in counts.most_common():
    print(f"{task}  {rows:,}")
PYTHON
```

## 专项训练公开语料底表

共享专项数据的公开语料底表 `data/processed/alignment/specialty_public.parquet` 含 **1,295,897 条**。本次新增 79,914 条，分布在 9 类任务。其余 17 类继续使用上版条目。表中列出的原有来源是各类旧版用量最高的两个。完整来源、计数与下载文件哈希写在 Parquet 的 `specialty_public_manifest` 中。

| 任务 | 上一版 | 本次新增 | 当前条数 | 主要原有来源 |
| --- | ---: | ---: | ---: | --- |
| JSON结构化 | 10,103 | 11,633 | 21,736 | `cluener2020`、`cmrc2018` |
| 信息分类 | 50,071 | 0 | 50,071 | `firefly_classification` |
| 信息摘要 | 37,052 | 0 | 37,052 | `firefly`、`belle_train_2m_cn` |
| 信息更新与实体辨别 | 12,212 | 0 | 12,212 | `msra_train`、`risawoz` |
| 其他中文问答 | 22,097 | 12 | 22,109 | `nlpcc_kbqa` |
| 写作与表达 | 137,554 | 0 | 137,554 | `firefly`、`belle_train_2m_cn` |
| 区分相近编号 | 32,896 | 0 | 32,896 | `public_notice_records.jsonl`、`cn_rail_lines.json` |
| 号码提取 | 48,211 | 1 | 48,212 | `cn_statistical_streets`、`cn_rail_lines` |
| 基础算术 | 16,557 | 0 | 16,557 | `math23k` |
| 多轮 JSON 多字段修改 | 8,956 | 0 | 8,956 | `public_notice_records.jsonl`、`tableqa_train_tables.jsonl` |
| 多轮交流 | 151,622 | 0 | 151,622 | `minimind`、`xdaily_reply` |
| 多轮修改 | 19,779 | 0 | 19,779 | `fcgec_edits`、`risawoz_request_revision` |
| 多轮字段追问 | 355 | 10,673 | 11,028 | `annotated_tableqa_train_tables.jsonl` |
| 多轮编号追问 | 15,848 | 0 | 15,848 | `public_notice_records.jsonl`、`cn_rail_lines.json` |
| 多轮记忆 | 39,083 | 44,106 | 83,189 | `risawoz`、`crosswoz_recall` |
| 字段提取 | 10,091 | 1,216 | 11,307 | `cmrc2018`、`cluener2020` |
| 实用建议 | 37,252 | 0 | 37,252 | `minimind`、`belle_train_2m_cn` |
| 摘要与标题 | 146,119 | 0 | 146,119 | `belle_train_2m_cn`、`minimind` |
| 改写润色 | 131,539 | 0 | 131,539 | `belle_train_2m_cn`、`firefly` |
| 日常交流 | 33,895 | 0 | 33,895 | `xdaily_reply`、`minimind_daily` |
| 知识解释 | 71,723 | 107 | 71,830 | `xinhua_idiom`、`minimind` |
| 礼貌改写 | 19,453 | 0 | 19,453 | `risawoz_polite`、`crosswoz_polite` |
| 翻译 | 85,846 | 293 | 86,139 | `belle_train_2m_cn`、`minimind` |
| 通知写作 | 11,402 | 0 | 11,402 | `lcsd_event_notice`、`macao_public_notice` |
| 阅读理解 | 25,139 | 11,873 | 37,012 | `drcd` |
| 顺序读取 | 41,128 | 0 | 41,128 | `tableqa_train`、`msra_train` |

### 补充语料和原文定位

| 上游数据 | 入选条数 | 原文定位与转换 |
| --- | ---: | --- |
| DuReader Robust | 13,090 | 从训练集按问题 ID 查原始中文问句和标注答案。检查答案在给定材料中的字符位置，保留问句和原文摘录。 [作者项目](https://github.com/baidu/DuReader/tree/master/DuReader-Robust) · [论文](https://aclanthology.org/2021.acl-short.120/) |
| DuEE 1.0 | 11,633 | 按训练行 ID 查原文及事件标注。JSON 中的字段值须与原文对应位置一致。 [下载及任务说明](https://github.com/PaddlePaddle/PaddleNLP/issues/447) |
| RiSAWOZ 补全标注 | 36,963 | `source_ref` 保存对话 ID 和轮次。附件是公开的任务 5 数据，使用原有的角色回复或前文补全标注，按 CC BY-NC 4.0 使用。 [作者项目](https://github.com/terryqj0107/RiSAWOZ/tree/1e2d3be2b25a0540519db1664a172d85ddd62b29#data-license) |
| ACL 2019 对话重写训练划分 | 17,816 | 按行号查原始前文、当前话语和人工改写。使用公开复现仓库的训练划分。 [训练文件](https://github.com/liu-nlper/dialogue-utterance-rewriter/blob/3e0289d12e9bbfe1fb350f2b7377efd732dc2896/data/train.txt) · [论文](https://aclanthology.org/P19-1003/) |
| COIG-CQIA | 412 | 按分文件及行号查人工答复及原版权字段。wikiHow 分文件在本次清洗后入选 0 条。 [作者数据卡](https://huggingface.co/datasets/m-a-p/COIG-CQIA) |

已有 `data/processed/alignment/specialty.parquet` 时，可以单独重建专项数据底表。以下命令只准备语料。

```bash
bash scripts/download_data.sh --sft-public
python -m src.alignment.sft.specialty
```
