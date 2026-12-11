"""Fine-tune a Korean encoder for ordered KCD code prediction.

Example: python train.py --train_csv data/sample.csv --output_dir out
"""

import argparse
import random

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from predict import clean_text, read_rows, select_codes


class CodeDataset(Dataset):
    def __init__(self, inputs, code_lists, num_labels):
        self.inputs = inputs
        self.code_lists = code_lists
        self.num_labels = num_labels

    def __len__(self):
        return len(self.code_lists)

    def __getitem__(self, index):
        item = {name: values[index] for name, values in self.inputs.items()}
        labels = torch.zeros(self.num_labels, dtype=torch.float32)
        labels[self.code_lists[index]] = 1
        item["labels"] = labels
        return item


def parse_codes(row, label_cols):
    codes = [str(row.get(column) or "").strip() for column in label_cols]
    return [code for code in codes if code]


def sequence_metrics(pred_lists, gold_lists):
    matches = [pred == gold for pred, gold in zip(pred_lists, gold_lists)]
    set_matches = [set(pred) == set(gold) for pred, gold in zip(pred_lists, gold_lists)]
    tp = sum(len(set(pred) & set(gold)) for pred, gold in zip(pred_lists, gold_lists))
    fp = sum(len(set(pred) - set(gold)) for pred, gold in zip(pred_lists, gold_lists))
    fn = sum(len(set(gold) - set(pred)) for pred, gold in zip(pred_lists, gold_lists))
    denominator = 2 * tp + fp + fn
    return {
        "seq_acc": float(sum(matches) / len(gold_lists)),
        "set_acc": float(sum(set_matches) / len(gold_lists)),
        "micro_f1": float(2 * tp / denominator) if denominator else 0.0,
    }


def make_compute_metrics(gold_lists):
    def compute_metrics(eval_pred):
        logits = eval_pred[0]
        # Evaluation preserves dataset order in this single-process example.
        return sequence_metrics(select_codes(torch.from_numpy(logits)), gold_lists)

    return compute_metrics


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--output_dir", default="out")
    parser.add_argument("--model_name", default="beomi/KcELECTRA-base-v2022")
    parser.add_argument("--text_col", default="text")
    parser.add_argument(
        "--label_cols", nargs="+", default=["code1", "code2", "code3", "code4", "code5"]
    )
    parser.add_argument("--max_length", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=float, default=200)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    rows = read_rows(args.train_csv, [args.text_col, *args.label_cols])
    examples = [(clean_text(row[args.text_col]), parse_codes(row, args.label_cols)) for row in rows]
    skipped = sum(not codes for _, codes in examples)
    examples = [(text, codes) for text, codes in examples if codes]
    print(f"Skipped {skipped} row(s) without labels")
    # Build the label set before splitting so codes seen only in validation rows still get an id.
    labels = sorted({code for _, codes in examples for code in codes})
    label2id = {label: index for index, label in enumerate(labels)}
    id2label = {index: label for label, index in label2id.items()}
    print(f"Rows: {len(examples)}, labels: {len(labels)}")
    indices = list(range(len(examples)))
    random.Random(args.seed).shuffle(indices)
    n_val = max(1, round(len(examples) * args.val_ratio))
    val_indices, train_indices = indices[:n_val], indices[n_val:]
    if not train_indices:
        raise SystemExit("No training rows left after the validation split")
    print(f"Train rows: {len(train_indices)}, val rows: {len(val_indices)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def make_dataset(indices):
        texts = [examples[index][0] for index in indices]
        inputs = tokenizer(
            texts,
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        code_lists = []
        gold_lists = []
        for example_index in indices:
            gold = [label2id[code] for code in examples[example_index][1]]
            code_lists.append(list(set(gold)))
            gold_lists.append(gold)
        return CodeDataset(inputs, code_lists, len(labels)), gold_lists

    train_dataset, _ = make_dataset(train_indices)
    eval_dataset, eval_gold = make_dataset(val_indices)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        problem_type="multi_label_classification",
        id2label=id2label,
        label2id=label2id,
    )
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        adam_epsilon=1e-8,
        weight_decay=0.0,
        max_grad_norm=1.0,
        # A value below 1 is read as a fraction of the total training steps.
        warmup_steps=0.06,
        lr_scheduler_type="linear",
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        logging_steps=args.eval_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="seq_acc",
        greater_is_better=True,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
        # Keep evaluation tensors from accumulating on the GPU.
        eval_accumulation_steps=8,
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=make_compute_metrics(eval_gold),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.model_max_length = args.max_length
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_state()
    print(trainer.evaluate())


if __name__ == "__main__":
    main()
