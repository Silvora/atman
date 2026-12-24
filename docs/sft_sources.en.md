# Multitask SFT data

[中文](sft_sources.md) · English

S and M share a base multitask SFT corpus across 22 tasks. It combines public dialogues, human-written questions and answers, and extraction and recall examples derived from upstream annotations. Training mixes batches from the selected multitask Parquet and the general SFT cache. [Training guide](sft.en.md)

## Download and build

Run the commands from the repository root with the pretrained tokenizer at `outputs/tokenizer/tokenizer.json`. The downloader stores raw inputs in `data/raw/`, verifies file sizes and SHA-256 checksums, and reuses matching files. [Download manifest and pinned revisions](../scripts/download_data.sh)

The preparation command cleans MiniMind and builds the shared caches without training either model. It requires the completed tokenizer and the evaluation files included in the pretraining download. The 22-task table is an intermediate file. The final mix also includes LogiQA, school records and retail dialogues. LogiQA training passages are assigned deterministically to SFT or DPO. The public validation and test passages are excluded. Counts below describe an earlier build. Consult the generated manifests for the current data.

```bash
bash scripts/download_data.sh --sft
bash scripts/sft.sh prepare m
```

The builder writes `data/raw/sft_multitask_full_zh.parquet`. Each row contains a conversation (`messages`), its task (`task`), its source (`source`) and a reference to the original record (`source_ref`). The builder scans the original training files listed below at their pinned revisions, with no per-task or per-source row limit. [Builder](../src/alignment/sft/build_multitask.py)

Each adapter extracts independent examples according to its task definition. A conversation can supply several contextual replies, and an annotated slot change can supply a recall question. The adapters choose a rendering for each instance without enumerating every wording, overlapping window or field permutation. Examples must pass the following checks.

- Each conversation ends with a complete user and assistant exchange. The entire conversation must fit in 512 training tokens including the start, role and end markers. Overlength examples are dropped in full.
- Across all sources and tasks, the builder keeps the first eligible example per complete sequence of user messages. Comparisons apply Unicode NFKC normalization and case folding and remove punctuation and whitespace.
- Individual prompts are checked against the general SFT validation split, the TinyBrain held-out files and the 40- and 66-question evaluation suites. When an adapter supplies the original prompt or history, it is also checked. The check detects exact matches after normalization. Paraphrases can still overlap. [Filtering rules](../src/alignment/sft/multitask.py) · [40 questions](../data/eval/multitask_zh.jsonl) · [66 questions](../data/eval/multitask_22_zh.jsonl)

## Sources and terms of use

| Source | Local source file | Content and upstream terms |
| --- | --- | --- |
| TinyBrain | `sft_small.parquet` | Dialogues for general SFT. Its training split also provides multitask candidates. Each upstream Parquet record carries a `source` and `license`. [Dataset](https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset) |
| MiniMind | `sft_t2t.jsonl` | Chinese questions, answers and multi-turn conversations. The dataset card lists Apache-2.0 and CC BY-NC 2.0. Examples retain the terms of their respective sources. [Dataset card](https://huggingface.co/datasets/jingyaogong/minimind_dataset) |
| BELLE | `belle_train_2m_cn.jsonl` | Chinese instructions and answers. The ModelScope release restricts the data and its derivatives to research use. The Hugging Face card also carries a GPL-3.0 tag. [Release notes](https://www.modelscope.cn/datasets/AI-ModelScope/train_2M_CN/resolve/cca8f4f8f85ff4cc0e25bc44c84af0ab9d16e74d/README.md) · [Dataset card](https://huggingface.co/datasets/BelleGroup/train_2M_CN) |
| Firefly | `firefly-train-1.1M.jsonl` | The builder reads `input` and `target` across Chinese tasks. Classification targets must match a choice in the prompt and contain only the selected label. For some text-matching examples, the builder appends the two choices implied by the original similarity question. The upstream `kind` field identifies the task whose source terms apply. [Dataset card](https://huggingface.co/datasets/YeungNLP/firefly-train-1.1M) · [Project](https://github.com/yangjianxin1/Firefly) |
| XDailyDialog | `xdailydialog_zh_train.txt` | The human-translated Chinese DailyDialog training set released by Liu et al. Original dialogue turns supply conversations and contextual replies. The authors identify CC BY-NC-SA 4.0 as the corpus license. [Paper](https://aclanthology.org/2023.acl-long.684/) · [License statement](https://github.com/liuzeming01/XDailyDialog/tree/6e7ecf54c9f169215b4b8c18995c7aac74117127#8-license) |
| CrossWOZ | `crosswoz_train.zip` | Chinese task-oriented conversations from the official training split. For extraction tasks, the builder checks organizational landlines and consecutive lists of entities against annotations in the original replies, then requests the phone number or a specific list item counted from either end. The repository includes an Apache-2.0 license. [Training data](https://github.com/thu-coai/CrossWOZ/tree/df82c9fdff91b9b130f2d6b89110d3870ba6260e/data/crosswoz) · [License](https://github.com/thu-coai/CrossWOZ/blob/df82c9fdff91b9b130f2d6b89110d3870ba6260e/LICENSE) |
| Math23K | `math23k_train.json` | Original training split from the SCNU203 mirror. The builder retains word problems whose numeric answer agrees with the exact value of the annotated arithmetic expression, and asks for just the number. The mirror lists MIT. Redistribution terms for the underlying questions require separate verification. [Original paper](https://aclanthology.org/D17-1088/) · [Mirror license](https://github.com/SCNU203/Math23k/blob/b1135a5dddc77bcc30b4e8b021b25c68d6e15dea/LICENSE) |
| CLUENER2020 | `cluener_public.zip` | Character offsets in the training set identify the entities for field extraction and JSON arrays or objects. Entity names are deduplicated in order of first appearance. The authors identify THUCTC and Sina as the sources of the news text. Their release documentation gives no separate corpus redistribution license. [Source and annotation guide](https://github.com/CLUEbenchmark/CLUENER2020/blob/2e8fccd1b8cde6b471fe440b9d766e920fb418ab/README.md) |
| CMRC 2018 | `cmrc2018_train.json` | The builder keeps the human-written question, checks its answer span, and extracts a contiguous passage containing the answer. Targets are the exact source phrase or a JSON object with that phrase under the key “答案”. The authors publish the data under CC BY-SA 4.0. [Paper](https://aclanthology.org/D19-1600/) · [License](https://github.com/ymcui/cmrc2018/blob/c0eb1b6ba219847457e6af3180da722bbeb656af/LICENCE) |
| RiSAWOZ | `risawoz_dst.zip` | From the official dialogue state tracking training split, the builder keeps 2–5 turns and adds a question about an annotated slot. Recall uses a value explicitly stated in an earlier user turn. Updates require both old and new values in the supplied history, with the latest value as the target. The authors license the data under CC BY-NC 4.0. [Paper](https://aclanthology.org/2020.emnlp-main.67/) · [Data license](https://github.com/terryqj0107/RiSAWOZ/tree/1e2d3be2b25a0540519db1664a172d85ddd62b29#data-license) |
| FCGEC | `fcgec_train_filtered.json` | The authors removed training sentences related to development and test cases. The builder applies their edit operations to a real draft and places the requested change in the conversation history or follow-up. The repository includes Apache-2.0. [Source and terms](https://github.com/xlxwalex/FCGEC/tree/851cfb043e9cca8bc2f866d46987e10b24b1b9d6/data) |
| LCQMC / BQ Corpus | `lcqmc.zip`, `bq_corpus.zip` | Training question pairs and banking requests. The target is the original wording. Inputs use aligned near-equivalent questions with different politeness, or remove courtesy markers from a source utterance. The License.pdf in each archive restricts use to non-commercial research or teaching. [Source and terms](https://aclanthology.org/C18-1166/) · [BQ Corpus](https://aclanthology.org/D18-1536/) |
| DRCD | `drcd_train.json` | Traditional Chinese training questions and passages, with answers checked against their character offsets. The authors specify CC BY-SA 3.0. [Source and terms](https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf) |
| NLPCC-KBQA | `nlpcc_kbqa.train` | Human-authored questions are paired with the object of a knowledge triple. Conflicting attributes and placeholder answers are filtered. The authors specify citation requirements. [Source and terms](https://github.com/nanduan/NLPCC-KBQA/tree/67977ca33fa628af67b41ae550aba6de002bedc5) |
| chinese-xinhua | `xinhua_idioms.json` | The question asks for a four-character idiom's meaning and the answer reproduces its dictionary entry. The repository carries MIT. Underlying entries retain their source terms. [Source and terms](https://github.com/pwxcoo/chinese-xinhua/tree/fe6d6c2e8baa82187f4c96bbe042e43f96c05666) |
| Administrative-divisions-of-China | `cn_statistical_streets.csv` | Names and codes are extracted from historical 2023 statistical divisions. Codes retain their leading zeros. The compilation lists WTFPL. [Source and terms](https://github.com/modood/Administrative-divisions-of-China/tree/c49d495b40ac73eb1a66f6eeae5f8fd10696f035) |
| chinese-railway-gtfs | `cn_rail_lines.json` | Station names and codes come from a historical railway snapshot for copying from supplied material. The publisher lists CC BY 4.0. [Source and terms](https://github.com/wensimehrp/chinese-railway-gtfs/releases/tag/gtfs-20261124-112841) |
| TableQA | `tableqa_train_tables.jsonl`, `tableqa_train_questions.jsonl` | Contiguous training rows supply ordered lists. Upstream questions with exactly one matching record supply entity lookups. The authors specify academic use only and prohibit commercial use and unauthorized public redistribution. [Source and terms](https://github.com/ZhuiyiTechnology/TableQA/tree/46aff3e65ff5db1f90a4094a3c4c411f673b3a5c) |
| MSRA NER | `msra_ner_bio_train.txt` | Training BIO tags for people, organizations and locations supply source spans and ordered entities. The mirror lists no separate data license. [Source and terms](https://github.com/yaleimeng/NER_corpus_chinese/tree/ddc7c5ada60a348907792495fd997d121d48949c/MSRA) |
| Macao SAR Government | `public_notice_records.jsonl` | Retrieved from the Macao SAR Government Portal on 2026-12-08. Historical public-service, registration and traffic notices supply original passages for the targets. Non-commercial use requires attribution and date of access. Third-party materials carry separate rights. [Source and terms](https://www.gov.mo/en/terms-of-use/) · [Portal](https://www.gov.mo/zh-hans/news/) |
| Hong Kong LCSD | `public_notice_records.jsonl` | Hong Kong Leisure and Cultural Services Department event archives. The builder formats published event titles, schedules and applicable admission details as notices, including Traditional Chinese text. Retain the source and archive date when using the data. [Source and terms](https://data.gov.hk/en/terms-and-conditions) · [DATA.GOV.HK](https://data.gov.hk/en-data/dataset/hk-lcsd-event-event-cultural) |

## Task counts and source lookup

The Parquet footer stores actual per-task counts, source contributions and filtering totals in `multitask_manifest`. The command below verifies the task counts from individual rows.

The verified Parquet contains **1,157,928 examples across 22 tasks**.

| Task | Rows | Task | Rows |
| --- | ---: | --- | ---: |
| Classification | 50,071 | Concept explanations | 71,723 |
| Summarization | 37,052 | Practical advice | 37,252 |
| Writing and expression | 137,554 | Everyday conversation | 33,895 |
| Basic arithmetic | 16,557 | Number extraction | 48,211 |
| Multi-turn conversation | 151,622 | Polite rewriting | 19,453 |
| Field extraction | 10,091 | Multi-turn recall | 39,083 |
| Summaries and titles | 146,119 | Notice writing | 11,402 |
| Editing and rewriting | 131,539 | Reading in sequence | 41,128 |
| Translation | 85,846 | Structured JSON | 10,103 |
| Reading comprehension | 25,139 | Multi-turn revision | 19,779 |
| Other Chinese questions and answers | 22,097 | Information updates and entity identification | 12,212 |

For a particular sample, read `source` to identify the file, then use `source_ref` to find the original.

- For `belle_train_2m_cn`, `firefly` and `firefly_classification`, the reference is a byte offset in JSONL. Open the file in binary mode and call `seek(offset)` followed by `readline()` to read the record.
- References for `minimind` point to the cleaned training file. They contain a numeric byte offset or `byte:<offset>:turns:1-<end>`. The latter selects the full conversation from message 1 through message `end`, including the target reply. The `minimind_daily` form `byte:<offset>:assistant:<n>` identifies the assistant message in its original dialogue.
- For `tinybrain_sft_train`, the reference contains the one-based Parquet row number, upstream source and license. Conversation prefixes can also carry the suffix `:turns:1-<end>`.
- For `xdailydialog_zh`, the reference contains the upstream filename, line number and message range starting at 1. For `xdaily_reply`, it identifies the line and zero-based target reply index. For `crosswoz`, it contains the dialogue ID and zero-based index of the target reply.
- `math23k` carries the original problem ID, `cluener2020` the one-based line number in the archived training file, and `cmrc2018` the upstream question ID.
- `risawoz` records a dialogue ID, turn range and domain-specific slot. `crosswoz_lookup` records the dialogue ID and the zero-based index of the service reply. `crosswoz_recall` also includes the domain.
- FCGEC references include the upstream UUID and reference-edit index. LCQMC and BQ references give the training line, side and conversion. A RiSAWOZ `risawoz_request_revision` references earlier and later values of the same slot in the same dialogue and changes the corresponding text once, as instructed.
- DRCD uses question IDs, NLPCC uses triple IDs, and dictionary examples use the headword. Tables, historical divisions and stations can be located by table and row. Macao notices retain the news URL, and Hong Kong events retain the archive timestamp and event ID.

## Coverage and verification

Polite rewrites mainly cover questions and service requests. Some prompts remove greetings or honorifics from the original polite question. Multi-turn revision focuses on local edits that depend on earlier text. Notices include historical Hong Kong event listings and Macao registration and public service changes. Dates and codes refer to the material supplied. Open questions, practical advice and writing examples retain upstream answers, which can contain awkward language and factual errors. [Writing conversion rules](../src/alignment/sources/writing.py)

Run this read-only check from the repository root to compare the rows with the embedded manifest.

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

## Public sources for multitask SFT

The publicly sourced base corpus contains 1,295,897 examples across the original 22 tasks and four additional tasks. That build added 79,914 examples in nine tasks from DuReader Robust, DuEE 1.0, RiSAWOZ, the published ACL 2019 dialogue rewriting train split, and COIG-CQIA. Each source reference identifies an upstream question, record, dialogue turn, or file and line. Per-task counts and source breakdowns are stored in the Parquet metadata under `specialty_public_manifest`. [Counts and upstream links](sft_sources.md#专项训练公开语料底表)

With the existing `data/processed/alignment/specialty.parquet`, download and rebuild the expanded dataset as follows.

```bash
bash scripts/download_data.sh --sft-public
python -m src.alignment.sft.specialty
```
