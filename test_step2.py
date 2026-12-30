"""Unit tests without model downloads. Integration tests use the two local splits."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from perturb import generate, protected
from step2 import build_bank, screens, run, read_validation, META, JUDGMENTS
from step2_graph import graph_bank, aligned, anchors
from step2_review import summarize, verify, panel


class Controlled(unittest.TestCase):
    def test_crossed(self):
        original = "What would happen if Earth had two moons?"
        rewrites = generate(original)
        self.assertEqual(
            [e.rewrite for e in rewrites],
            [
                "What would occur if Earth had two moons?",
                "If Earth had two moons, what would happen?",
                "If Earth had two moons, what would occur?",
            ],
        )
        self.assertEqual(len({e.parts for e in rewrites}), 1)
        self.assertEqual(len({tuple(e.record("qqp", 2)[2]) for e in rewrites}), 1)

    def test_date_both_directions(self):
        a = "The museum opened in 1992 ."
        b = "In 1992 , the museum opened ."
        for source, target in [(a, b), (b, a)]:
            rewrites = generate(source)
            self.assertEqual(rewrites[1].rewrite, target)
            self.assertTrue(all("1992" in e.rewrite for e in rewrites))

    def test_scope(self):
        for s in [
            "How do I know if this is right?",
            "The school opened in 1942 and closed in 1954 .",
            "What happens if I ask if they agree?",
            "Who wrote the books?",
            "What happened yesterday?",
        ]:
            self.assertFalse(
                any(e.kind in ("order", "voice", "both") for e in generate(s))
            )

    def test_voice(self):
        self.assertEqual(
            generate("Who built the Berlin Wall?")[0].rewrite,
            "By whom was the Berlin Wall built?",
        )

    def test_polarity_and_modal(self):
        e = generate("What would happen if I didn't take 2 trains?")[-1]
        self.assertEqual(protected(e.original), protected(e.rewrite))
        self.assertFalse(aligned("I can go now.", "I cannot go now."))
        self.assertFalse(
            aligned("We paid 12 dollars today.", "We paid 120 dollars today.")
        )

    def test_partner_and_label_independence(self):
        s = "What happens if it rains?"
        pairs = [(s, "Will I get wet?", 1), (s, "Will I get wet?", 0)]
        self.assertEqual(
            build_bank("", pairs[:1], set())[0], build_bank("", pairs[1:], set())[0]
        )
        self.assertEqual(build_bank("", pairs, set())[1]["repeated_source"], 1)
        self.assertFalse(
            build_bank("", [(s, "If it rains what happens?", 1)], set())[0]
        )
        self.assertFalse(build_bank("", pairs, {0, 1})[0])

    def test_triangles(self):
        a, b, z = (
            "The school is located in Rome .",
            "Where is the school?",
            "The school is situated in Rome .",
        )
        t = [(a, b, 0), (a, z, 1), (z, b, 0)]

        def got(data):
            return [
                e.rewrite
                for i, es in graph_bank(data, set(), screens)[0]
                if i == 0
                for e in es
            ]

        self.assertEqual(got(t), [z])
        for bad in [
            t[:2],
            t[:2] + [(z, b, 1)],
            t + [(z, b, 1)],
            [(a, b, 0), (a, z, 0), (z, b, 0)],
        ]:
            self.assertFalse(got(bad))

    def test_roles(self):
        s = "The father was Adam and the son was John ."
        t = "The father was John and the son was Adam ."
        self.assertNotEqual(anchors(s), anchors(t))
        self.assertEqual(
            aligned(
                "The meeting began yesterday morning .",
                "The meeting yesterday morning began .",
            ).kind,
            "observed_move",
        )

    def test_rejection_keeps_bundle_incomplete(self):
        g = generate("What happens if it rains?")
        items = {j: ({}, e.record("qqp", 4), 0) for j, e in enumerate(g)}
        ratings = dict.fromkeys(items, ("yes",) * 3 + ("no",) * 2)
        self.assertEqual(len(summarize(items, ratings, ratings)[1]), 3)
        for verdict in [
            ("yes",) * 5,
            ("yes",) * 3 + ("no", "yes"),
            ("unsure",) * 5,
            ("no",) * 5,
        ]:
            other = {**ratings, 1: verdict}
            for x in (ratings, other):
                accepted, whole, _ = summarize(items, x, other)
                self.assertEqual((len(accepted), len(whole)), (2, 0))

    def test_form_tampering(self):
        row = dict.fromkeys(META, "x")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "form.csv"
            for forged in [[], [row], [{**row, "fixed": "other"}], [row, row]]:
                with f.open("w", newline="") as target:
                    w = csv.DictWriter(target, fieldnames=META + JUDGMENTS)
                    w.writeheader()
                    w.writerows(forged)
                with self.assertRaises(ValueError):
                    verify(f, {"x": (row, None, None)})


@unittest.skipUnless(
    all(Path(f"data/{ds}_validation.parquet").is_file() for ds in ("qqp", "paws")),
    "install validation splits first",
)
class Integration(unittest.TestCase):
    def test_reproduce_and_roundtrip(self):
        from explain import align

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "panel"
            with redirect_stdout(io.StringIO()):
                run(root)
            self.assertEqual(
                json.loads((root / "summary.json").read_text()),
                json.loads(Path("step2_results.json").read_text()),
            )
            rows = {ds: read_validation(ds) for ds in ("qqp", "paws")}
            for name in ("bank", "observed"):
                for ds, i, cuts, kind, repl, order in json.loads(
                    (root / (name + ".json")).read_text()
                ):
                    a, b, y = rows[ds][i]
                    before, after, idx = align(a, cuts, repl, order)
                    self.assertEqual(" ".join(before), " ".join(a.split()))
                    self.assertEqual(protected(a), protected(" ".join(after)))
                    self.assertNotEqual(" ".join(after), b)
            items = panel(root)
            self.assertEqual(len(items), 65)
            # Synthetic ratings exercise the file format only. No saved approvals.
            verified = []
            for tag in "AB":
                f = root / ("reviewer_" + tag + ".csv")
                with self.assertRaises(ValueError):
                    verify(f, items)
                with f.open(encoding="utf-8-sig") as stream:
                    sheet = list(csv.DictReader(stream))
                with f.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=META + JUDGMENTS)
                    writer.writeheader()
                    for row in sheet:
                        pair = "yes" if items[row["id"]][2] else "no"
                        writer.writerow(
                            {**row, **dict(zip(JUDGMENTS, ["yes"] * 3 + [pair] * 2))}
                        )
                verified.append(verify(f, items))
            approved, complete, _ = summarize(items, *verified)
            self.assertEqual((len(approved), len(complete)), (65, 30))


if __name__ == "__main__":
    unittest.main()
