"""Run the two explanation branches and measure agreement on aligned edits."""

import argparse
from itertools import permutations
import csv
import json
import random
from pathlib import Path
from itertools import islice
import numpy as np
import torch
import lightgbm as lgb
from train import (
    read,
    norm,
    training_rows,
    BertTokenizerFast,
    BertForSequenceClassification,
)
from explain import align, compare, explain, fuzzy

FEATURES = [
    "word_overlap",
    "bigram_overlap",
    "length_gap",
    "negation_gap",
    "number_mismatch",
    "shared_words",
    "shorter_length",
    "first_word_match",
]


def features(a, b):
    x, y = norm(a).split(), norm(b).split()

    def overlap(left, right):
        return len(left & right) / max(1, len(left | right))

    def bigrams(seq):
        return set(zip(seq, seq[1:]))

    def neg(seq):
        return sum(
            w in {"not", "no", "never", "without", "neither", "cannot"} for w in seq
        )

    def numbers(seq):
        return {w for w in seq if any(c.isdigit() for c in w)}

    return [
        overlap(set(x), set(y)),
        overlap(bigrams(x), bigrams(y)),
        abs(len(x) - len(y)),
        abs(neg(x) - neg(y)),
        int(numbers(x) != numbers(y)),
        len(set(x) & set(y)),
        min(len(x), len(y)),
        int(x[:1] == y[:1]),
    ]


def average(xs):
    valid = [x for x in xs if x is not None]
    return float(np.mean(valid)) if valid else None


def fidelity(y, p, q):
    # q is an unbounded regression estimate. Use raw q for fidelity and TreeSHAP.
    return dict(
        n=len(p),
        bert_accuracy=average((p >= 0.5) == y),
        bert_yes_rate=average(p >= 0.5),
        label_fidelity=average((p >= 0.5) == (q >= 0.5)),
        mae=average(abs(p - q)),
        constant_label_fidelity=max(average(p >= 0.5), average(p < 0.5)),
    )


def run(args):
    if args.steps < 2 or args.audit_n < 1 or args.student_n < 1:
        raise ValueError("Check sample counts and integration steps")
    root = Path("runs") / args.run
    meta = json.loads((root / "experiment.json").read_text())
    output = Path("results") / args.out
    output.mkdir(parents=True, exist_ok=False)
    model = BertForSequenceClassification.from_pretrained(root).eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizerFast.from_pretrained(root)

    @torch.no_grad()
    def predict(pairs):
        scores = []
        for i in range(0, len(pairs), 32):
            left, right = zip(*pairs[i : i + 32])
            batch = tokenizer(
                list(left), list(right), padding=True, return_tensors="pt"
            )
            if batch.input_ids.shape[1] > 512:
                raise ValueError("Long pair needs separate review")
            scores.extend(
                model(**batch.to(model.device)).logits.softmax(-1)[:, 1].tolist()
            )
        return np.array(scores)

    # Use disjoint evaluation data to check the student. Its training targets are teacher scores.
    train = list(
        islice(training_rows(meta["seed"]), min(args.student_n, meta["n_train"]))
    )
    train_scores = predict([(a, b) for a, b, _ in train])
    student = lgb.LGBMRegressor(
        n_estimators=80,
        num_leaves=12,
        learning_rate=0.06,
        random_state=meta["seed"],
        n_jobs=3,
        verbosity=-1,
    )
    student.fit(
        np.array([features(a, b) for a, b, _ in train]),
        train_scores,
        feature_name=FEATURES,
    )
    tree = student.booster_
    tree.save_model(str(output / "student.txt"))
    edits = json.loads(Path(args.edits).read_text())
    if not edits:
        raise ValueError("No candidate edits supplied")
    report = {
        "training": meta,
        "settings": vars(args),
        "feature_order": FEATURES,
        "audit": {},
        "edits": {},
    }
    all_rows = {}
    rows = []
    for ds in ["qqp", "paws"]:
        all_rows[ds] = read(ds + "_validation")
        used = {i for name, i, *_ in edits if name == ds}
        pool = [i for i in range(len(all_rows[ds])) if i not in used]
        audit = random.Random(17).sample(pool, args.audit_n)
        samples = [all_rows[ds][i] for i in audit]
        p = predict([(a, b) for a, b, y in samples])
        q = tree.predict(np.array([features(a, b) for a, b, y in samples]))
        report["audit"][ds] = fidelity(np.array([y for a, b, y in samples]), p, q)
        report["audit"][ds]["student_beats_majority"] = bool(
            report["audit"][ds]["label_fidelity"]
            > report["audit"][ds]["constant_label_fidelity"]
        )
        report["audit"][ds]["constant_score_mae"] = average(
            abs(p - np.median(train_scores))
        )
        print(ds, report["audit"][ds], flush=True)

    details = []
    for ds, i, cuts, kind, replacements, order in edits:
        a, b, label = all_rows[ds][i]
        original, variant, order = align(a, cuts, replacements, order)
        x, y = [" ".join(chunks) for chunks in (original, variant)]
        if not torch.equal(
            tokenizer(a, b, return_tensors="pt").input_ids,
            tokenizer(x, b, return_tensors="pt").input_ids,
        ):
            raise ValueError("Whitespace normalization changed encoding")
        inverse = np.argsort(order)
        orig = explain(model, tokenizer, original, b, args.steps)
        edit = explain(model, tokenizer, variant, b, args.steps)
        # Alternative reference is a sensitivity test, not an estimate of sampling noise.
        alt0 = explain(model, tokenizer, original, b, args.steps, "pad")
        alt1 = explain(model, tokenizer, variant, b, args.steps, "pad")
        p = np.array([orig["p"], edit["p"]])
        matrix = np.array([features(x, b), features(y, b)])
        q = tree.predict(matrix)
        contributions = tree.predict(matrix, pred_contrib=True)
        np.testing.assert_allclose(contributions.sum(1), q, atol=1e-6)
        same = bool((p[0] >= 0.5) == (p[1] >= 0.5))
        local_ok = bool(
            np.all((q >= 0.5) == (p >= 0.5)) and max(abs(p - q)) <= args.tol
        )
        err = max(t["ig_residual"] for t in (orig, edit, alt0, alt1))
        row = dict(
            dataset=ds,
            index=i,
            kind=kind,
            label=label,
            original=p[0],
            rewrite=p[1],
            flip=int(not same),
            score_change=abs(p[0] - p[1]),
            ig_error=err,
            student_original=q[0],
            student_rewrite=q[1],
            student_ok=int(local_ok),
        )
        detail = {
            "key": [ds, i, kind],
            "order": order,
            "original": orig,
            "rewrite": edit,
            "tree": contributions,
        }
        for method in ["ig", "shap"]:
            aligned = compare(orig[method], edit[method][inverse])
            position = compare(orig[method], edit[method])
            reference = min(
                compare(orig[method], alt0[method])["overlap"] or 0,
                compare(edit[method], alt1[method])["overlap"] or 0,
            )
            usable = same and (method != "ig" or err <= 0.01)
            row[method + "_usable"] = int(usable)
            row[method + "_aligned"] = aligned["overlap"]
            row[method + "_position"] = position["overlap"]
            if len(order) <= 6:
                permuted = [
                    compare(orig[method], edit[method][list(index)])["overlap"]
                    for index in permutations(range(len(order)))
                ]
                row[method + "_random"] = average(permuted)
            else:
                row[method + "_random"] = None
            row[method + "_top2"] = aligned["top2"]
            row[method + "_reference"] = reference
            row[method + "_alt"] = compare(alt0[method], alt1[method][inverse])[
                "overlap"
            ]
            # Average deletion effect of top-ranked phrase versus uniformly chosen phrase.
            row[method + "_deletion_gain"] = average(
                [
                    abs(z["removal"][np.argmax(abs(z[method]))])
                    - np.mean(abs(z["removal"]))
                    for z in (orig, edit)
                ]
            )
            decision = (
                fuzzy(aligned["overlap"], reference)
                if usable
                else {"decision": "excluded"}
            )
            detail[method + "_rules"] = decision
            row[method + "_fuzzy"] = decision["decision"]
        row["tree_overlap"] = (
            compare(*contributions[:, :-1])["overlap"]
            if same and local_ok and report["audit"][ds]["student_beats_majority"]
            else None
        )
        details.append(detail)
        rows.append(row)
    for ds in ["qqp", "paws"]:
        group = [r for r in rows if r["dataset"] == ds]
        if not group:
            continue
        stats = dict(
            n=len(group),
            flips=sum(r["flip"] for r in group),
            mean_score_change=average([r["score_change"] for r in group]),
            local_pass=sum(r["student_ok"] for r in group),
            tree_eligible=sum(r["tree_overlap"] is not None for r in group),
        )
        for method in ["ig", "shap"]:
            sub = [r for r in group if r[method + "_usable"]]
            stats[method] = {
                "n": len(sub),
                **{
                    k: average([r[method + "_" + k] for r in sub])
                    for k in [
                        "aligned",
                        "position",
                        "top2",
                        "reference",
                        "alt",
                        "deletion_gain",
                    ]
                },
            }
        report["edits"][ds] = stats
    with (output / "edits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output / "attributions.json").write_text(
        json.dumps(details, default=lambda x: x.tolist(), allow_nan=False)
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["edits"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="pilot")
    parser.add_argument("--out", default="replication")
    parser.add_argument("--edits", default="edits.json")
    parser.add_argument("--audit-n", type=int, default=500)
    parser.add_argument("--student-n", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--tol", type=float, default=0.10)
    run(parser.parse_args())
