"""Paired diagnostics. Bootstrap by source, keeping all variants of a pair together."""

from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import numpy as np


def cluster_ci(rows, key, seed=41):
    groups = defaultdict(list)
    for row in rows:
        value = key(row)
        if value is not None:
            groups[row["dataset"], row["index"]].append(value)
    if not groups:
        return None
    means = np.array([np.mean(g) for g in groups.values()])
    rng = np.random.default_rng(seed)
    estimates = [rng.choice(means, size=len(means)).mean() for _ in range(2000)]
    return dict(
        sources=len(means),
        mean=float(means.mean()),
        interval=np.quantile(estimates, [0.025, 0.975]).tolist(),
    )


def summarize(rows):
    result = {}
    for ds, kind in sorted({(r["dataset"], r["kind"]) for r in rows}):
        subset = [r for r in rows if r["dataset"] == ds and r["kind"] == kind]
        block = {
            "flip_rate": cluster_ci(subset, lambda r: float(r["flip"])),
            "score_change": cluster_ci(subset, lambda r: float(r["score_change"])),
        }
        for method in ["ig", "shap"]:
            eligible = [
                r
                for r in subset
                if r[method + "_usable"] == "1" and r[method + "_aligned"]
            ]
            block[method + "_overlap"] = cluster_ci(
                eligible, lambda r: float(r[method + "_aligned"])
            )
            block[method + "_alignment_gain"] = cluster_ci(
                eligible,
                lambda r: float(r[method + "_aligned"])
                - float(r[method + "_position"]),
            )
        common = [
            r
            for r in subset
            if all(
                r[m + "_usable"] == "1" and r[m + "_aligned"] for m in ("ig", "shap")
            )
        ]
        block["paired_ig_minus_shap"] = cluster_ci(
            common, lambda r: float(r["ig_aligned"]) - float(r["shap_aligned"])
        )
        result[ds + "_" + kind] = block
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with (args.directory / "edits.csv").open() as f:
        records = list(csv.DictReader(f))
    (args.directory / "diagnostics.json").write_text(
        json.dumps(summarize(records), indent=2)
    )
