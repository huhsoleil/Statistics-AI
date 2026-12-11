# Cause-of-death coding with a pretrained Korean encoder

## Overview

This folder contains training and inference examples for a multi-label classifier that maps a single free-text cause-of-death entry to up to five ordered codes of the Korean Standard Classification of Diseases (KCD), the national adaptation of ICD-10. The classifier is built by fine-tuning a pretrained Korean encoder. Trained weights and training data are not included.

`train.py` fine-tunes the classifier. `predict.py` writes code predictions. `data/sample.csv` shows the expected CSV format.

## Requirements

Tested with Python 3.12. The commands in this README are run from the `cause-of-death-coding` folder.

```
cd cause-of-death-coding
pip install -r requirements.txt
```

This installs `torch`, `transformers`, and `accelerate`. A GPU is recommended for real data, but the sample runs on CPU. For a GPU, install the CUDA build of torch 2.15.0 for your system first (see pytorch.org); pip keeps it because it matches the pinned version.

## Data

| Column | Meaning |
| --- | --- |
| `text` | Cause-of-death text |
| `code1` to `code5` | Ordered KCD codes |

The file must be a UTF-8 CSV with a header row (a byte order mark is accepted), and text that contains commas must be quoted. Code columns may be empty, and the order of the codes matters. Each code is used as a label as written, apart from trimming surrounding whitespace, so a value containing `/` stays one label. In the text, runs of whitespace are collapsed to a single space. Rows without any code are skipped during training.

The training data were provided by the Ministry of Data and Statistics (Republic of Korea) under a separate agreement and are not publicly available.

`data/sample.csv` contains a few frequent entries to show the file format. It is not meant for reproducing any result.
Rights to the sample data remain with the Ministry of Data and Statistics and are not covered by the license of this folder.
Codes in the sample file are written without a dot.

## Quick start

```
python train.py --train_csv data/sample.csv --output_dir out --epochs 5
python predict.py --model_dir out --input_csv data/sample.csv --output_csv predictions.csv
```

The first run downloads the pretrained model from the Hugging Face Hub. `train.py` saves the selected model and its tokenizer directly in `out`, which is the folder to pass to `predict.py`. The `checkpoint-*` subfolder only holds the state for resuming training and can be deleted. Metrics from the small sample are not meaningful.

## Training setup

| Setting | Value |
| --- | --- |
| Pretrained model | `beomi/KcELECTRA-base-v2022` |
| Classifier | `AutoModelForSequenceClassification` with `problem_type="multi_label_classification"` (sigmoid outputs, binary cross-entropy loss) |
| Training loop | Hugging Face `Trainer` |
| Maximum token length | 32 |
| Optimizer | AdamW, learning rate 5e-5, eps 1e-8, weight decay 0 |
| Learning rate schedule | Linear warmup over the first 6% of steps, then linear decay |
| Per-device batch size | 1024 |
| Maximum epochs | 200 |
| Evaluation and checkpointing | Every 500 steps and at the end of training |
| Early stopping | Stop after 10 evaluations without an improvement in sequence accuracy, then keep the best checkpoint |
| Gradient clipping | Maximum norm 1.0 |
| Seed | 42 |
| Train/validation split | Random 80/20 |
| Precision | bf16 on GPUs with native bf16 support, otherwise fp32 |

Settings that have a command-line option (`--model_name`, `--max_length`, `--lr`, `--batch_size`, `--epochs`, `--eval_steps`, `--patience`, `--seed`, `--val_ratio`) are shown with their default values. The others are fixed in `train.py`.

## Inference and evaluation

Codes are selected for each row as follows, both in `predict.py` and when `train.py` evaluates the model.

1. Compute probabilities as the sigmoid of the logits clipped to [-50, 50], and keep the codes whose probability is greater than 0.5.
2. If no code qualifies, keep the code with the largest unclipped logit.
3. Sort the selected codes by unclipped logit in descending order and keep at most five.

`predict.py` writes the input columns followed by `pred1` to `pred5` (selected codes) and `prob1` to `prob5` (their probabilities). It does not compute metrics.

`train.py` reports three metrics on the validation split. Sequence accuracy counts a row as correct only when the selected codes match the reference codes in the same order. Set accuracy applies the same check without regard to order. Micro F1 pools code-level true positives, false positives and false negatives over all rows. Sequence accuracy also drives early stopping and checkpoint selection, so these values are not held-out test results. The metrics of the selected checkpoint are printed at the end of training.

## Using your own data

Use a CSV with the same columns, or pass your own column names with `--text_col` and `--label_cols`. For another language, set `--model_name` to a pretrained encoder for that language. Codes are treated as plain strings, so other ICD-10-based code systems work without changes. Adjust `--batch_size` and `--eval_steps` to the size of your data.

`predict.py` uses the maximum token length that `train.py` stores with the model. Its `--threshold` and `--max_codes` options change the selection rule above at prediction time, while checkpoint selection during training always uses 0.5 and five codes. During evaluation the logits for all validation rows are collected in host memory, so check memory use when both the validation set and the label space are large.

Preprocessing and postprocessing rules used in the operational coding system are not included. The sample data cannot reproduce the results reported in the paper.

## License and citation

The code is released under the [MIT License](LICENSE.md).

Citation details will be added when the paper is published.
