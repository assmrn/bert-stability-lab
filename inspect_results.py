"""Print key outcomes from a completed run. No third-party dependencies."""

import csv
import json
import argparse
from pathlib import Path
from statistics import mean


def read(folder, name):
    with (folder / name).open() as f:
        return list(csv.DictReader(f))


def summary(folder):
    audit = json.loads((folder / "report.json").read_text())["audit"]
    symmetry = read(folder, "symmetry.csv")
    ig = read(folder, "swap_ig.csv")
    for ds in ["qqp", "paws"]:
        predictions = [r for r in symmetry if r["dataset"] == ds]
        scores = [r for r in ig if r["dataset"] == ds]
        if len(predictions) != len(scores):
            raise ValueError("Run swap_explanations.py to completion")
        recovered = lost = 0
        for p in predictions:
            ab, ba = (int(float(p[col]) >= 0.5) for col in ["p_ab", "p_ba"])
            if ab != ba:
                if ab == int(p["gold"]):
                    lost += 1
                else:
                    recovered += 1
        matched = [r for r in scores if r["same_label"] == "1"]
        valid = [r for r in matched if r["overlap"] and float(r["max_error"]) <= 0.01]
        print(
            ds,
            len(scores),
            "Flips",
            lost + recovered,
            "correct to wrong",
            lost,
            "wrong to correct",
            recovered,
        )
        print(
            "Student label agreement / majority:",
            round(audit[ds]["label_fidelity"], 3),
            round(audit[ds]["constant_label_fidelity"], 3),
        )
        print("No flip:", len(matched), "Usable IG:", len(valid))
        if valid:
            print(
                "Mean signed mass overlap, mean top-2 overlap:",
                *(
                    round(mean(float(r[k]) for r in valid), 4)
                    for k in ["overlap", "signed_top2"]
                )
            )
            print(
                "No signed top-2 match:",
                sum(float(r["signed_top2"]) == 0 for r in valid),
            )
    edits = read(folder, "edits.csv")
    for kind in sorted(set(r["kind"] for r in edits)):
        for method in ["ig", "shap"]:
            eligible = [
                r
                for r in edits
                if r["kind"] == kind
                and r[method + "_usable"] == "1"
                and r[method + "_aligned"]
            ]
            if eligible:
                print(
                    kind,
                    method,
                    len(eligible),
                    "position / aligned / shuffled:",
                    *(
                        round(mean(values), 4) if values else None
                        for values in (
                            [
                                float(row[method + "_" + metric])
                                for row in eligible
                                if row[method + "_" + metric]
                            ]
                            for metric in ("position", "aligned", "random")
                        )
                    )
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "folder", nargs="?", type=Path, default=Path("results/pilot_final")
    )
    summary(cli.parse_args().folder)
