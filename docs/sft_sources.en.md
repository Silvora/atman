# Multitask SFT data

[中文](sft_sources.md) · English

S and M share one multitask SFT dataset. Build it once for both sizes. The builder takes Chinese instructions and multi-turn conversations from six public sources, maps the roles and records each example's location in its source file. Training alternates batches from the resulting Parquet and the general SFT cache. [Training guide](sft.en.md)

## Download and build

Run these commands from the repository root with the pretrained tokenizer at `outputs/tokenizer/tokenizer.json`. The eight downloads total about 17.57 GB. Allow additional disk space for the cleaned MiniMind split and the final Parquet. The downloader verifies file sizes and SHA-256 checksums, and reuses matching files. [Pinned revisions, URLs and checksums](../scripts/download_data.sh)

```bash
bash scripts/download_data.sh --sft
python -m src.alignment.prepare_minimind
python -m src.alignment.multitask_data
```

1. The downloader writes the six sources to `data/raw/`. TinyBrain supplies two additional files used to exclude evaluation prompts, `sft_heldout.parquet` and `eval_tasks.parquet`.
2. The cleaner reads `data/raw/sft_t2t.jsonl` and writes `data/processed/minimind/train.jsonl`. A hash split with seed 42 assigns about 98% of valid conversations to training. The published index locates selected records by byte offset in this exact split. To reuse an identical split elsewhere, pass `--train /path/to/train.jsonl` to `python -m src.alignment.multitask_data`. [Selection index](../data/curated/minimind_train_offsets.jsonl)
3. The builder deduplicates normalized user histories and excludes matching user messages from the general SFT validation set, TinyBrain held-out prompts and the repository's 40-question suite. It keeps complete contexts and answers that fit in a 512-token window and writes `data/raw/sft_multitask_zh.parquet` with four columns, `messages`, `task`, `source` and `source_ref`. [Selection code](../src/alignment/multitask_expand.py)

## Sources and terms of use

| Source | Local source file | Content and upstream terms |
| --- | --- | --- |
| TinyBrain | `sft_small.parquet` | Dialogues for general SFT. Its training split also provides multitask candidates. Each upstream Parquet record carries a `source` and `license`. [Dataset](https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset) |
| MiniMind | `sft_t2t.jsonl` | Chinese questions, answers and multi-turn conversations. The dataset card lists Apache-2.0 and CC BY-NC 2.0. Examples retain the terms of their respective sources. [Dataset card](https://huggingface.co/datasets/jingyaogong/minimind_dataset) |
| BELLE | `belle_train_2m_cn.jsonl` | Chinese instructions and answers. The ModelScope release restricts the data and its derivatives to research use. The Hugging Face card also carries a GPL-3.0 tag. [Release notes](https://www.modelscope.cn/datasets/AI-ModelScope/train_2M_CN/resolve/cca8f4f8f85ff4cc0e25bc44c84af0ab9d16e74d/README.md) · [Dataset card](https://huggingface.co/datasets/BelleGroup/train_2M_CN) |
| Firefly | `firefly-train-1.1M.jsonl` | The builder reads `input` and `target` across Chinese tasks. The upstream `kind` field identifies the task whose source terms apply. [Dataset card](https://huggingface.co/datasets/YeungNLP/firefly-train-1.1M) · [Project](https://github.com/yangjianxin1/Firefly) |
| XDailyDialog | `xdailydialog_zh_train.txt` | The human-translated Chinese DailyDialog training set released by Liu et al. The builder selects complete dialogue prefixes and maps speaker roles. The authors identify CC BY-NC-SA 4.0 as the corpus license. [Paper](https://aclanthology.org/2023.acl-long.684/) · [License statement](https://github.com/liuzeming01/XDailyDialog/tree/6e7ecf54c9f169215b4b8c18995c7aac74117127#8-license) |
| CrossWOZ | `crosswoz_train.zip` | Task-oriented Chinese dialogue with references and corrections to previous turns. Examples come from the official training split. The repository includes an Apache-2.0 license. [Training data](https://github.com/thu-coai/CrossWOZ/tree/df82c9fdff91b9b130f2d6b89110d3870ba6260e/data/crosswoz) · [License](https://github.com/thu-coai/CrossWOZ/blob/df82c9fdff91b9b130f2d6b89110d3870ba6260e/LICENSE) |

## Task counts and source lookup

One build with these revisions, the project tokenizer and a cap of 10,000 examples per category yielded 129,793 conversations. Category sizes vary considerably. Task names come from local selection rules, and the answers come from upstream records. The Parquet metadata field `multitask_manifest` records counts, the breakdown by source and answer-length statistics for each build.

| Task | Count | Task | Count |
| --- | ---: | --- | ---: |
| Classification | 10,000 | Concept explanations | 7,617 |
| Summarization | 10,000 | Practical advice | 5,393 |
| Writing and expression | 10,000 | Everyday conversation | 4,310 |
| Basic arithmetic | 10,000 | Number extraction | 1,126 |
| Multi-turn conversation | 10,000 | Polite rewriting | 608 |
| Field extraction | 10,000 | Multi-turn recall | 265 |
| Summaries and titles | 10,000 | Notice writing | 180 |
| Editing and rewriting | 10,000 | Reading in sequence | 176 |
| Translation | 10,000 | Structured JSON | 76 |
| Reading comprehension | 10,000 | Multi-turn revision | 70 |
| Other Chinese questions and answers | 9,909 | Information updates and entity identification | 63 |

For a particular sample, read `source` to identify the file, then use `source_ref` to find the original.

- For `minimind`, `belle_train_2m_cn` and `firefly`, the reference is a byte offset in JSONL. Open the file in binary mode, call `seek(int(source_ref))`, then `readline()`. MiniMind offsets refer to the cleaned training split. The `minimind_daily` variant records the line and assistant turn instead.
- For `tinybrain_sft_train`, the reference contains the one-based Parquet row number, upstream source and license.
- For `xdailydialog_zh`, the reference contains the upstream filename, line number and turn range. For `crosswoz`, it contains the dialogue ID and zero-based index of the target reply.
