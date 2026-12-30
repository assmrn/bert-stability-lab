"""Label-preserving control: reverse the order of the two complete sentences."""

import argparse
import csv
import json
from pathlib import Path
import random
import numpy as np
import torch
from train import BertForSequenceClassification, BertTokenizerFast, read


def run(directory):
    settings = json.loads((directory / "report.json").read_text())["settings"]
    root = Path("runs") / settings["run"]
    model = BertForSequenceClassification.from_pretrained(root).eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    tok = BertTokenizerFast.from_pretrained(root)
    edits = json.loads(Path(settings["edits"]).read_text())
    summary = {}
    with (directory / "symmetry.csv").open("w", newline="") as handle, torch.no_grad():
        writer = csv.writer(handle)
        writer.writerow(["dataset", "row", "gold", "p_ab", "p_ba"])
        for ds in ["qqp", "paws"]:
            data = read(ds + "_validation")
            used = {i for name, i, *_ in edits if name == ds}
            selected = random.Random(17).sample(
                [i for i in range(len(data)) if i not in used], settings["audit_n"]
            )
            scores = []
            for start in range(0, len(selected), 16):
                pairs = []
                for idx in selected[start : start + 16]:
                    a, b, _ = data[idx]
                    pairs.extend([(a, b), (b, a)])
                left, right = zip(*pairs)
                batch = tok(list(left), list(right), padding=True, return_tensors="pt")
                if batch.input_ids.shape[1] > 512:
                    raise ValueError("Review long pair")
                scores.extend(
                    model(**batch.to(model.device)).logits.softmax(-1)[:, 1].tolist()
                )
            p, q = np.array(scores).reshape(-1, 2).T
            gold = np.array([data[i][2] for i in selected])
            writer.writerows(zip([ds] * len(gold), selected, gold, p, q))
            summary[ds] = dict(
                n=len(gold),
                flips=int(((p >= 0.5) != (q >= 0.5)).sum()),
                ab_correct=int(((p >= 0.5) == gold).sum()),
                ba_correct=int(((q >= 0.5) == gold).sum()),
                mean_abs_change=float(abs(p - q).mean()),
            )
            print(ds, summary[ds], flush=True)
    (directory / "symmetry.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
