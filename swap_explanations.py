"""Follow the same sentence when it moves from segment 0 to 1. No rewrite alignment needed."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from train import BertTokenizerFast, BertForSequenceClassification, read
from explain import compare


def integrate(model, tok, pairs, steps):
    a, b = zip(*pairs)
    features = tok(list(a), list(b), padding=True, return_tensors="pt")
    tracked = [0, 1] * (len(a) // 2)
    indices = [
        [j for j, s in enumerate(features.sequence_ids(i)) if s == side]
        for i, side in enumerate(tracked)
    ]
    ids = features.pop("input_ids").to(model.device)
    base = ids.clone()
    for i, idx in enumerate(indices):
        base[i, idx] = tok.mask_token_id
    for i in range(0, len(a), 2):
        assert torch.equal(ids[i, indices[i]], ids[i + 1, indices[i + 1]])
    features = features.to(model.device)
    with torch.no_grad():
        embed = model.get_input_embeddings()
        start = embed(base)
        difference = embed(ids) - start
        p = model(input_ids=ids, **features).logits.softmax(-1)[:, 1]
        baseline = model(input_ids=base, **features).logits.softmax(-1)[:, 1]
    grad = torch.zeros_like(start)
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    for node, weight in zip(nodes, weights):
        x = (start + difference * ((node + 1) / 2)).requires_grad_(True)
        prob = model(inputs_embeds=x, **features).logits.softmax(-1)[:, 1]
        grad += torch.autograd.grad(prob.sum(), x)[0] * (weight / 2)
    scores = (grad * difference).sum(-1)
    error = abs(scores.sum(-1) - (p - baseline))
    return [
        (p[i].item(), error[i].item(), scores[i, idx].cpu().numpy())
        for i, idx in enumerate(indices)
    ]


def refine(directory, model, tok, steps):
    path = directory / "swap_ig.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    tables = {ds: read(ds + "_validation") for ds in ["qqp", "paws"]}
    for row in rows:
        if float(row["max_error"]) <= 0.01:
            continue
        a, b, _ = tables[row["dataset"]][int(row["row"])]
        (p, e, x), (q, g, y) = integrate(model, tok, [(a, b), (b, a)], steps)
        result = compare(x, y)
        assert int(row["same_label"]) == int((p >= 0.5) == (q >= 0.5))
        row.update(
            max_error=max(e, g),
            overlap=result["overlap"],
            signed_top2=result["top2"],
            steps=steps,
        )
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def run(args):
    directory = args.directory
    meta = json.loads((directory / "report.json").read_text())
    root = Path("runs") / meta["settings"]["run"]
    tok = BertTokenizerFast.from_pretrained(root)
    model = (
        BertForSequenceClassification.from_pretrained(root)
        .eval()
        .to("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.requires_grad_(False)
    if args.refine:
        return refine(directory, model, tok, args.steps)
    with (directory / "symmetry.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (directory / "swap_ig.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "row",
                "same_label",
                "max_error",
                "overlap",
                "signed_top2",
                "steps",
            ]
        )
        for ds in ["qqp", "paws"]:
            subset = [r for r in rows if r["dataset"] == ds]
            data = read(ds + "_validation")
            for start in range(0, len(subset), args.batch):
                items = subset[start : start + args.batch]
                pairs = []
                for item in items:
                    a, b, _ = data[int(item["row"])]
                    pairs.extend([(a, b), (b, a)])
                values = integrate(model, tok, pairs, args.steps)
                for item, (p, e, x), (q, g, y) in zip(items, values[::2], values[1::2]):
                    np.testing.assert_allclose(
                        [p, q], [float(item["p_ab"]), float(item["p_ba"])], atol=2e-5
                    )
                    result = compare(x, y)
                    writer.writerow(
                        [
                            ds,
                            item["row"],
                            int((p >= 0.5) == (q >= 0.5)),
                            max(e, g),
                            result["overlap"],
                            result["top2"],
                            args.steps,
                        ]
                    )
                if start % 100 == 0:
                    f.flush()
                    print(ds, start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Recompute residuals above 0.01 at the specified steps",
    )
    run(parser.parse_args())
