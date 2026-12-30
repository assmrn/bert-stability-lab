"""Train BERT on QQP, excluding sentences that appear in evaluation data."""

from pathlib import Path
import argparse
import json
import random
import re
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import BertForSequenceClassification, BertTokenizerFast, set_seed


def read(split):
    first, second = (
        ("question1", "question2")
        if split.startswith("qqp")
        else ("sentence1", "sentence2")
    )
    data = pq.read_table("data/" + split + ".parquet", columns=[first, second, "label"])
    return [
        (a, b, y)
        for a, b, y in zip(*(col.to_pylist() for col in data.columns))
        if a and b
    ]


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def training_rows(seed):
    excluded = {
        norm(s)
        for split in ["qqp_validation", "paws_validation", "paws_test"]
        for a, b, _ in read(split)
        for s in (a, b)
    }
    rows = read("qqp_train")
    random.Random(seed).shuffle(rows)
    seen = set()
    for a, b, label in rows:
        key = tuple(sorted((norm(a), norm(b))))
        if key in seen or excluded.intersection(key):
            continue
        seen.add(key)
        yield a, b, label


def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path("runs") / args.run
    root.mkdir(parents=True, exist_ok=False)
    tokenizer = BertTokenizerFast.from_pretrained("data/" + args.model)
    model = BertForSequenceClassification.from_pretrained(
        "data/" + args.model, num_labels=2
    ).to(device)
    rows = []
    for row in training_rows(args.seed):
        rows.append(row)
        if args.limit and len(rows) >= args.limit:
            break
    print("Training pairs:", len(rows), device, flush=True)
    encoded = tokenizer(
        [a for a, b, l in rows],
        [b for a, b, l in rows],
        max_length=128,
        truncation=True,
    )
    labels = torch.tensor([l for a, b, l in rows])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        model.train()
        losses = []
        order = np.random.permutation(len(rows))
        for start in range(0, len(rows), args.batch):
            ids = order[start : start + args.batch]
            batch = tokenizer.pad(
                [{k: encoded[k][i] for k in encoded} for i in ids], return_tensors="pt"
            )
            opt.zero_grad(set_to_none=True)
            loss = model(**batch.to(device), labels=labels[ids].to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            if len(losses) % 100 == 0:
                print(epoch, len(losses), np.mean(losses[-100:]), flush=True)
        print("Epoch mean loss", epoch + 1, np.mean(losses), flush=True)
    model.save_pretrained(root)
    tokenizer.save_pretrained(root)
    (root / "experiment.json").write_text(
        json.dumps(dict(vars(args), n_train=len(rows)), indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="pilot")
    parser.add_argument("--model", default="tiny", choices=["tiny", "base"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit", type=int, default=16000, help="0 for all filtered QQP training pairs"
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0001)
    train(parser.parse_args())
