"""Export blind review sheets and convert independent ratings to rewrite decisions."""

import argparse
import csv
import json
from pathlib import Path
from explain import align
from train import read

fields = [
    "source",
    "rewrite",
    "fixed",
    "score_forward",
    "score_backward",
    "facts",
    "valid",
    "alignment_ok",
]


def recommendations(forward, backward, facts):
    # Fuzzy assistance only. Scores are ratings of information preservation on a 0–4 scale.
    if (
        facts not in {"same", "unclear", "changed"}
        or not 0 <= min(forward, backward) <= max(forward, backward) <= 4
    ):
        raise ValueError("Invalid rating")
    if facts == "changed":
        return "reject"
    if facts == "unclear":
        return "review"
    low = min(forward, backward) / 4
    degrees = {
        "accept": max(0, 2 * low - 1),
        "review": 1 - abs(2 * low - 1),
        "reject": max(0, 1 - 2 * low),
    }
    ranks = sorted(degrees, key=degrees.get, reverse=True)
    return ranks[0] if degrees[ranks[0]] - degrees[ranks[1]] > 0.2 else "review"


def sheet(edits, output):
    tables = {d: read(d + "_validation") for d in ["qqp", "paws"]}
    with open(output, "x", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["id", *fields, "source_chunks", "rewrite_chunks", "order"])
        for idx, (ds, i, cuts, kind, replace, order) in enumerate(edits):
            a, b, _ = tables[ds][i]
            x, y, order = align(a, cuts, replace, order)
            writer.writerow(
                [
                    idx,
                    a,
                    " ".join(y),
                    b,
                    "",
                    "",
                    "",
                    "",
                    "",
                    " | ".join(x),
                    " | ".join(y),
                    order,
                ]
            )


def adjudicate(edits, files, output):
    if len(files) != 2:
        raise ValueError("Use two independently filled forms.")
    forms = []
    for path in files:
        with open(path, newline="") as f:
            form = list(csv.DictReader(f))
            keyed = {int(r["id"]): r for r in form}
            if len(form) != len(edits) or set(keyed) != set(range(len(edits))):
                raise ValueError("Missing or duplicate row")
            forms.append(keyed)
    accepted = []
    decisions = []
    tables = {d: read(d + "_validation") for d in ["qqp", "paws"]}
    for idx, edit in enumerate(edits):
        ds, i, cuts, kind, replace, order = edit
        a, b, _ = tables[ds][i]
        _, y, _ = align(a, cuts, replace, order)
        ratings = [form[idx] for form in forms]
        for r in ratings:
            if (r["source"], r["rewrite"], r["fixed"]) != (a, " ".join(y), b):
                raise ValueError("Mismatched review sheet")
            if any(
                r[col] not in ["yes", "no", "unsure"]
                for col in ["valid", "alignment_ok"]
            ):
                raise ValueError("Complete both verdicts for every row")
        facts = {r["facts"] for r in ratings}
        advice = recommendations(
            *(
                sum(float(r[col]) for r in ratings) / 2
                for col in ["score_forward", "score_backward"]
            ),
            facts.pop() if len(facts) == 1 else "unclear"
        )
        approved = all(
            r["valid"] == r["alignment_ok"] == "yes" and r["facts"] == "same"
            for r in ratings
        )
        decisions.append(
            {"id": idx, "fuzzy_advice": advice, "unanimously_approved": approved}
        )
        if approved:
            accepted.append(edit)
    Path(output).write_text(json.dumps(accepted, indent=2))
    Path(output + ".audit.json").write_text(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--edits", default="edits.json")
    cli.add_argument("--forms", nargs=2)
    cli.add_argument("--output", required=True)
    args = cli.parse_args()
    edits = json.loads(Path(args.edits).read_text())
    if args.forms:
        adjudicate(edits, args.forms, args.output)
    else:
        sheet(edits, args.output)
