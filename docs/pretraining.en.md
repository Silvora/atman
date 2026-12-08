# Pretrain a base model

[中文](pretraining.md) · English · [Project home](../README.en.md)

Atman trains S and M from random weights by predicting the next token at each position. Both sizes use the same tokenizer and encoded corpus. Run the commands below from the repository root.

## Set up the environment

The project has been tested with Python 3.12. Skip the first line if you already have the `atman` environment. GPU training requires a CUDA build of PyTorch compatible with your hardware.

```bash
conda create -n atman python=3.12 -y
conda activate atman
python -m pip install -r requirements.txt
```

To check the model implementation on CPU before downloading the corpus, run `python -m unittest discover -s tests -p 'test_model.py'`.

## 1. Download the corpus

The download script requires Bash, curl and a SHA-256 utility.

```bash
bash scripts/download_data.sh
```

The script fetches a pinned revision of the TinyBrain pretraining corpus and its accompanying files. It verifies each file’s size and SHA-256 digest. Pretraining uses the `text` column of `data/raw/pretrain_mini.parquet`, a 10.3 GB download. Rerun the command after an interruption to reuse verified files and resume the download. [Download manifest and sources](../scripts/download_data.sh)

On the full corpus, the cleaned SQLite database takes about 22.3 GB and the three encoded files total about 11.5 GB. These and the source Parquet occupy about 44 GB combined. Allow additional space for logs, checkpoints and temporary files.

## 2. Train the tokenizer and encode the corpus

```bash
bash scripts/train_tokenizer.sh
```

The script runs in the background and prints a `tail -f` command. Wait until the log shows `分词完成` (tokenization complete) before starting pretraining. The tokenizer configuration controls these four steps. [Tokenizer configuration](../configs/tokenizer.json)

1. Normalize line endings and trim leading and trailing whitespace. Filter empty documents, overlong documents and text containing reserved markers. Remove exact duplicates after normalization.
2. Split documents by SHA-256, targeting 98% for training, 1% for validation and 1% for testing.
3. Train a byte-level BPE tokenizer on up to the first 100 MB of UTF-8 training text. The vocabulary includes 8,192 entries counting the special tokens.
4. Add BOS and EOS to each document, concatenate documents within each split, and write little-endian uint16 token IDs.

| Output | Contents |
| --- | --- |
| `data/processed/pretrain/` | Cleaned document database and processing report |
| `outputs/tokenizer/tokenizer.json` | Tokenizer for encoding and inference |
| `data/tokenized/pretrain/` | `train.bin`, `validation.bin`, `test.bin` and a `manifest.json` with counts and checksums |

S and M read the existing tokenizer and encoded corpus directly. Running the tokenizer command again cleans the corpus, trains the vocabulary, and encodes the documents from scratch. The previous outputs remain available during the build. On success, the old directories are renamed with a common `.previous-<timestamp>` suffix, and the new outputs are published at the configured paths. A rebuild requires space for another set of processed and encoded data.

## 3. Pick a model and train it

| Model | Layers | Hidden size | Feed-forward size | Attention heads | Parameters | Training window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 8 | 512 | 1,408 | 8 | 29,893,120 | 512 tokens |
| M | 12 | 768 | 2,048 | 12 | 91,245,312 | 512 tokens |

Both sizes use causal multi-head self-attention, RoPE, RMSNorm and SwiGLU. The input embedding and output projection share weights, counted once in the table. [Model implementation](../src/model.py) · [S configuration](../configs/pretrain_s.json) · [M configuration](../configs/pretrain_m.json)

Set `MODEL=s` or `MODEL=m` in your shell. The script uses the active environment’s CUDA build of PyTorch and single-node distributed data parallel training when multiple GPUs are selected.

```bash
MODEL=s
bash scripts/pretrain.sh "$MODEL" 0,1
```

Replace `0,1` with a single GPU ID such as `0` for single-GPU training. To train S and then M on the same GPUs, run `bash scripts/pretrain.sh both 0,1`.

Each run starts at step zero with randomly initialized weights. The selected configuration’s `epochs` field defaults to 2. Set it to 3 to train for three full epochs in the new run. Each update uses up to 16 windows (`batch_size=8` × `gradient_accumulation=2`), or 8,192 target tokens across all GPUs. AdamW warms up to `3e-4` over the first 1% of updates, then follows a cosine schedule ending at `3e-5`. [Training loop](../src/pretraining/training.py)

The script prints the background PID and a command to follow the log. Detailed metrics go to JSONL files under `outputs/logs/pretrain_s/` or `outputs/logs/pretrain_m/`. Training saves `latest.pt` at the start and at 10%, 25%, 50%, 75% and 100% of the budget. Validation also runs every 10,000 steps.

| Checkpoint | Purpose |
| --- | --- |
| `outputs/checkpoints/pretrain_{s,m}/latest.pt` | Most recent model and update count saved during this run |
| `best.pt` in the same directory | Weights with the lowest validation loss among saved checkpoints, used for text completion and general SFT |

To stop training, run `kill PID` with the number printed by the script. When you rerun training for that size, the trainer renames the existing nonempty checkpoint directory to `<original-name>.previous-<timestamp>` alongside the new run. The new checkpoints use the configured path. Both runs can use the same encoded corpus.

## 4. Test text completion and read validation metrics

```bash
bash scripts/generate.sh "$MODEL" --prompt "春天到了，" --max-new-tokens 64
```

Omit `--prompt` to enter interactive text completion. Each input starts a separate text. Generation stops at EOS or the new-token limit. Continue with supervised fine-tuning to train role-based dialogue and instruction following. [SFT guide](sft.en.md)

The recorded two-epoch runs each completed 1,372,656 updates on a corpus containing 5,622,394,206 training tokens. Each validation sampled 40 evenly spaced windows, or 20,480 target tokens. The table reports the final cross-entropy loss and its exponential, perplexity (PPL).

| Model | Validation loss | Validation PPL |
| --- | ---: | ---: |
| S | 2.7975 | 16.40 |
| M | 2.5396 | 12.67 |
