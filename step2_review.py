"""Rebuild a sampled panel from the local validation files, then verify two forms."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
from step2_graph import anchors
from step2 import (
    DATASETS,
    JUDGMENTS,
    META,
    KINDS,
    collect,
    pick,
    read_validation,
    make_sheet,
    digest,
    write_json,
)


def panel(run):
    info = json.loads((run / "summary.json").read_text())
    old = json.loads(Path("edits.json").read_text())
    rng = random.Random(info["seed"])
    items = {}
    for ds in DATASETS:
        rows = read_validation(ds)
        groups, _, retrieved, _ = collect(
            ds, rows, {i for name, i, *_ in old if name == ds}
        )
        for i, edits in pick(groups + retrieved, rows, rng, info["per_bucket"]):
            for e in edits:
                row = make_sheet(ds, i, rows[i][1], e)
                items[row["id"]] = (row, e.record(ds, i), rows[i][2])
    if not items or digest([e for _, e, _ in items.values()]) != info["sample_digest"]:
        raise ValueError("Empty panel or a changed dataset, template or sample")
    return items


def verify(path, items):
    filled = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != META + JUDGMENTS:
            raise ValueError(f"Unexpected columns in {path}")
        for row in reader:
            uid = row["id"]
            if (
                uid in filled
                or uid not in items
                or None in row
                or any(row[k] != items[uid][0][k] for k in META)
            ):
                raise ValueError(f"Unknown, duplicate or changed row {uid}")
            verdicts = tuple((row[k] or "").strip().lower() for k in JUDGMENTS)
            if not set(verdicts) <= {"yes", "no", "unsure"}:
                raise ValueError(f"Fill every judgment with yes, no or unsure at {uid}")
            filled[uid] = verdicts
    if filled.keys() != items.keys():
        raise ValueError("Missing rows")
    return filled


def summarize(items, left, right):
    reasons = Counter()
    report = {}
    accepted = []
    matched = []
    groups = defaultdict(list)
    agreement = {
        k: sum(left[u][j] == right[u][j] for u in items)
        for j, k in enumerate(JUDGMENTS)
    }
    for uid, (row, edit, label) in items.items():
        x, y = left[uid], right[uid]
        if x != y:
            reason = "disagreement"
        elif "unsure" in x:
            reason = "uncertain"
        elif "no" in x[:3]:
            reason = "failed_" + JUDGMENTS[x.index("no")]
        elif x[3] != x[4]:
            reason = "pair_relationship_changed"
        elif x[3] != ("yes" if label == 1 else "no"):
            reason = "source_label_conflict"
        else:
            reason = "approved"
            accepted.append(edit)
        reasons[reason] += 1
        groups[tuple(edit[:2])].append((edit, reason))
        report[uid] = dict(
            group=edit[:2],
            kind=edit[3],
            reason=reason,
            ratings=[x, y],
            check_anchors=edit[3].startswith("observed_")
            and anchors(row["source"]) != anchors(row["rewrite"]),
        )
    for bundle in groups.values():
        if {edit[3] for edit, _ in bundle} == set(KINDS) and all(
            reason == "approved" for _, reason in bundle
        ):
            matched.extend(e for e, _ in bundle)
    return (
        accepted,
        matched,
        dict(
            total=len(items),
            counts=reasons,
            matching_ratings=agreement,
            complete_sets=len(matched) // 3,
            decisions=report,
        ),
    )


def adjudicate(run, paths, out):
    if paths[0].samefile(paths[1]):
        raise ValueError("Two separate, independently completed forms required")
    items = panel(run)
    approved, complete, report = summarize(items, *(verify(p, items) for p in paths))
    out.mkdir(exist_ok=False, parents=True)
    write_json(out / "audit.json", report)
    write_json(out / "approved.json", approved)
    write_json(out / "complete.json", complete)
    print(
        f"{len(approved)}/{len(items)} approved, {len(complete)//3} complete matched sets"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("forms", nargs=2, type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    adjudicate(args.run, args.forms, args.out)
