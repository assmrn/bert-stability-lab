"""Build a reproducible validation-only candidate bank and a blinded review sample."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
from step2_graph import graph_bank

from perturb import generate, words, protected

DATASETS = ("qqp", "paws")
FORMS = ("reviewer_A", "reviewer_B")
META = ["id", "source", "rewrite", "fixed", "source_chunks", "rewrite_chunks", "order"]
JUDGMENTS = ["equivalent", "natural", "alignment", "original_pair", "new_pair"]
KINDS = ("wording", "order", "both")


def digest(value):
    return sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def read_validation(ds):
    import pyarrow.parquet as pq

    cols = ["question1", "question2"] if ds == "qqp" else ["sentence1", "sentence2"]
    table = pq.read_table(f"data/{ds}_validation.parquet", columns=cols + ["label"])
    return [
        (a, b, y)
        for a, b, y in zip(*(col.to_pylist() for col in table.columns))
        if a and b
    ]


def dice(a, b):
    return (
        2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))
        if a and b
        else 0.0
    )


def surface(a, b):
    x, y = words(a), words(b)
    return dice(x, y), dice(list(zip(x, x[1:])), list(zip(y, y[1:])))


def screens(a, b):
    # Negative diagnostic only. These are surface measures, never gold equivalence.
    u, v = surface(a, b)
    ok = protected(a) == protected(b)

    def high(x, lo, hi):
        return min(1.0, max(0.0, (x - lo) / (hi - lo)))

    # Product fuzzy AND with linear shoulder membership functions.
    score = high(u, 0.7, 1.0) * high(v, 0.2, 0.8)
    return {
        "same_word_counts": bool(words(a)) and Counter(words(a)) == Counter(words(b)),
        "hard": ok and u >= 0.85 and v >= 0.5,
        "fuzzy": ok and score >= 0.5,
    }


def diagnostic(rows):
    # Use natural pairs ONLY to probe automatic filters, never to accept rewrites.
    labels = Counter(y for _, _, y in rows)
    tally = {k: Counter() for k in ("same_word_counts", "hard", "fuzzy")}
    for a, b, y in rows:
        for k, passes in screens(a, b).items():
            if passes:
                tally[k][y] += 1
    return {
        k: {
            "accepted_positives": v[1],
            "accepted_negatives": v[0],
            "positive_total": labels[1],
            "negative_total": labels[0],
        }
        for k, v in tally.items()
    }


def build_bank(ds, rows, pilot):
    seen = set()
    counts = Counter()
    groups = []
    for i, (a, b, _) in enumerate(rows):
        if i in pilot:
            counts["pilot_row"] += 1
            continue
        edits = generate(a)
        if not edits:
            counts["no_template"] += 1
            continue
        # Do not use either the original label or model outputs to choose candidates.
        key = tuple(words(a))
        if any(words(b) == words(s) for s in [a, *[e.rewrite for e in edits]]):
            counts["identical_to_partner"] += 1
            continue
        if key in seen:
            counts["repeated_source"] += 1
            continue
        seen.add(key)
        counts["retained"] += 1
        groups.append((i, edits))
    assert sum(counts.values()) == len(rows)
    return groups, counts


def collect(ds, rows, pilot, trace=None):
    groups, counts = build_bank(ds, rows, pilot)
    excluded = {tuple(words(rows[i][0])) for i, _ in groups}
    retrieved, audit = graph_bank(rows, pilot, screens, excluded, trace)
    return groups, counts, retrieved, audit


def safe_cell(x):
    return "'" + x if x.lstrip().startswith(("=", "-", "+", "@")) else x


def make_sheet(ds, i, b, edit):
    row = edit.record(ds, i)
    data = [
        edit.original,
        edit.rewrite,
        b,
        " | ".join(edit.parts),
        " | ".join(edit.out[k] for k in edit.order),
        json.dumps(edit.order),
    ]
    return dict(zip(META, ["e" + digest([row, *data])[:15], *map(safe_cell, data)]))


def pick(groups, rows, rng, n):
    # Balanced by template group where possible, deliberately not representative.
    buckets = defaultdict(list)
    for i, edits in groups:
        buckets["crossed" if len(edits) == 3 else edits[0].kind].append((i, edits))
    used = set()
    for name in [
        "crossed",
        "voice",
        "order",
        "wording",
        "observed_span",
        "observed_move",
    ]:
        bucket = buckets[name]
        rng.shuffle(bucket)
        chosen = 0
        for i, edits in bucket:
            if chosen >= n:
                break
            pair = {tuple(words(t)) for t in rows[i][:2]} | {
                tuple(words(e.rewrite)) for e in edits
            }
            if used & pair:
                continue
            used.update(pair)
            yield i, edits
            chosen += 1


def make_forms(out, sheets, seed):
    for j, name in enumerate(FORMS):
        shuffled = sheets.copy()
        random.Random(seed + j + 1).shuffle(shuffled)
        with (out / (name + ".csv")).open("x", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=META + JUDGMENTS)
            w.writeheader()
            w.writerows(shuffled)


def run(out, n=5, seed=41):
    if n <= 0:
        raise ValueError("Choose a positive sample size")
    out.mkdir(parents=True, exist_ok=False)
    old = json.loads(Path("edits.json").read_text())
    rng = random.Random(seed)
    sample = []
    bank = []
    observed = []
    sheets = []
    info = {"seed": seed, "per_bucket": n, "splits": {}}
    for ds in DATASETS:
        rows = read_validation(ds)
        trace = []
        groups, counts, retrieved, audit = collect(
            ds, rows, {i for name, i, *_ in old if name == ds}, trace
        )
        write_json(out / (ds + "_graph.json"), trace)
        observed.extend(e.record(ds, i) for i, es in retrieved for e in es)
        selected = list(pick(groups + retrieved, rows, rng, n))
        rules = Counter()
        kinds = Counter()
        for i, edits in groups:
            rules[edits[0].rule] += 1
            for e in edits:
                bank.append(e.record(ds, i))
                kinds[e.kind] += 1
        for i, edits in selected:
            for e in edits:
                sample.append(e.record(ds, i))
                sheets.append(make_sheet(ds, i, rows[i][1], e))
        info["splits"][ds] = {
            "validation_rows": len(rows),
            "retrieval": audit,
            "flow": counts,
            "rules_by_source": rules,
            "candidates_by_type": kinds,
            "matched_sets": sum(len(es) == 3 for _, es in groups),
            "sample_sources": len(selected),
            "sample_edits": sum(len(es) for _, es in selected),
            "surface_diagnostic_on_original_pairs": diagnostic(rows),
        }
    write_json(out / "observed.json", observed)
    info.update(
        observed_digest=digest(observed),
        bank_digest=digest(bank),
        sample_digest=digest(sample),
    )
    write_json(out / "bank.json", bank)
    write_json(out / "sample.json", sample)
    write_json(out / "summary.json", info)
    make_forms(out, sheets, seed)
    print(json.dumps(info, indent=2))
    print("Unreviewed. Do not send the candidate bank directly to the model.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/step2"))
    cli.add_argument("--per-bucket", type=int, default=5)
    cli.add_argument("--seed", type=int, default=41)
    args = cli.parse_args()
    run(args.out, args.per_bucket, args.seed)
