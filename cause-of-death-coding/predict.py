"""Predict KCD codes for each row of a CSV file with a model trained by train.py.

Example: python predict.py --model_dir out --input_csv data/sample.csv
"""

import argparse
import csv
import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def clean_text(value):
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def read_rows(path, columns):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames or []
        missing = [column for column in columns if column not in names]
        if missing:
            raise SystemExit(f"Missing column(s): {', '.join(missing)}")
        rows = []
        for row in reader:
            if None in row:
                raise SystemExit(
                    f"Line {reader.line_num}: more fields than the header "
                    "(quote text that contains commas)"
                )
            rows.append(row)
        return rows


def select_codes(logits, threshold=0.5, max_codes=5):
    selected = []
    for raw in logits.float():
        # Clamping only affects the probabilities; the fallback and the ordering use the raw logits.
        probabilities = torch.sigmoid(raw.clamp(-50, 50))
        indices = (probabilities > threshold).nonzero(as_tuple=True)[0].tolist()
        if not indices:
            indices = [int(torch.argmax(raw).item())]
        indices.sort(key=lambda index: (-raw[index].item(), index))
        selected.append(indices[:max_codes])
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", default="predictions.csv")
    parser.add_argument("--text_col", default="text")
    parser.add_argument("--max_length", type=int)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max_codes", type=int, default=5)
    args = parser.parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    max_length = args.max_length or tokenizer.model_max_length
    rows = read_rows(args.input_csv, [args.text_col])
    predictions = []
    for start in range(0, len(rows), args.batch_size):
        texts = [clean_text(row[args.text_col]) for row in rows[start:start + args.batch_size]]
        inputs = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        inputs = {name: value.to(device) for name, value in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits.cpu()
        probabilities = torch.sigmoid(logits.float().clamp(-50, 50))
        choices = select_codes(logits, args.threshold, args.max_codes)
        predictions.extend(
            (indices, [float(values[index]) for index in indices])
            for indices, values in zip(choices, probabilities)
        )

    fields = list(rows[0]) if rows else [args.text_col]
    fields += [f"pred{index}" for index in range(1, args.max_codes + 1)]
    fields += [f"prob{index}" for index in range(1, args.max_codes + 1)]
    with open(args.output_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, (indices, probabilities) in zip(rows, predictions):
            output = dict(row)
            for position in range(args.max_codes):
                if position < len(indices):
                    index = indices[position]
                    output[f"pred{position + 1}"] = str(model.config.id2label[index])
                    output[f"prob{position + 1}"] = f"{probabilities[position]:.4f}"
                else:
                    output[f"pred{position + 1}"] = ""
                    output[f"prob{position + 1}"] = ""
            writer.writerow(output)
    print(f"Wrote {len(rows)} row(s) to {args.output_csv}")


if __name__ == "__main__":
    main()
