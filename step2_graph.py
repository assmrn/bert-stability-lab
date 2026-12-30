"""Retrieve one-span edits and exact block moves with three observed edges."""

from collections import Counter, defaultdict
import re
from difflib import SequenceMatcher
from perturb import Edit, protected, words


def aligned(a, z):
    x, y = a.split(), z.split()
    if (
        max(len(x), len(y)) > 40
        or min(len(x), len(y)) < 4
        or protected(a) != protected(z)
        or words(a) == words(z)
        or x[-1][-1] != y[-1][-1]
    ):
        return None
    ops = SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
    tags = [t for t, *_ in ops]
    # Only accept one internal substitution between two unchanged anchors.
    if tags == ["equal", "replace", "equal"]:
        _, i, j, k, l = ops[1]
        if (
            max(j - i, l - k) > 4
            or not words(" ".join(x[i:j]))
            or not words(" ".join(y[k:l]))
        ):
            return None
        parts = tuple(" ".join(x[lo:hi]) for _, lo, hi, _, _ in ops)
        new = (parts[0], " ".join(y[k:l]), parts[2])
        kind = "observed_span"
        order = (0, 1, 2)
    elif tags in (
        ["equal", "insert", "equal", "delete", "equal"],
        ["equal", "delete", "equal", "insert", "equal"],
    ):
        # A real move has exactly the same text in the deleted and inserted block.
        parts = tuple(" ".join(x[lo:hi]) for _, lo, hi, _, _ in ops if lo < hi)
        order = (0, 2, 1, 3)
        if [parts[j] for j in order] != [
            " ".join(y[lo:hi]) for _, _, _, lo, hi in ops if lo < hi
        ]:
            return None
        kind = "observed_move"
        new = parts
    else:
        return None
    e = Edit(parts, new, order, kind, "observed triangle")
    e.check(" ".join(x))
    if e.rewrite != " ".join(y):
        raise ValueError("Retrieved phrase alignment changed the text")
    return e


def anchors(text):
    """Heuristic ordered runs of capitals and numerals. Not a named entity model."""
    items = []
    run = []
    for token in text.split() + [""]:
        if token[:1].isupper() or re.search(r"\d", token):
            run.append(token.strip(".,?!"))
        elif run:
            items.append(tuple(run))
            run = []
    return items


def graph_bank(rows, pilot, screens, excluded=(), trace=None):
    # Graph identity uses exact raw sentences. Skip self-edges and label conflicts.
    links = {}
    edges = defaultdict(lambda: defaultdict(set))
    for i, (a, b, y) in enumerate(rows):
        if i not in pilot and a != b:
            links.setdefault(tuple(sorted((a, b))), i)
            edges[a][b].add(y)
            edges[b][a].add(y)
    counts = Counter()
    checks = {key: Counter() for key in ("all", "hard", "fuzzy", "anchor_check")}
    failed = set()
    groups = []
    seen = set(excluded)
    triples = set()
    for i, (a, b, y) in enumerate(rows):
        if i in pilot or words(a) == words(b) or len(edges[a][b]) != 1:
            continue
        for z in sorted(edges[a].keys() & edges[b].keys()):
            if (
                (a, b, z) in triples
                or len(edges[a][z]) != 1
                or len(edges[b][z]) != 1
                or words(z) == words(b)
            ):
                continue
            triples.add((a, b, z))
            e = aligned(a, z)
            if not e:
                continue
            # Only now reveal labels for A-Z and Z-B to audit surface-only decisions.
            same_meaning = edges[a][z] == {1}
            same_relation = edges[b][z] == {y}
            filters = screens(a, z)
            filters["anchor_check"] = anchors(a) == anchors(z)
            record = dict(
                source=i,
                source_to_variant=links[tuple(sorted((a, z)))],
                partner_to_variant=links[tuple(sorted((b, z)))],
                changed_pair=not same_relation,
                matched_meaning=same_meaning,
                kind=e.kind,
                filters=filters,
                retained=False,
            )
            if trace is not None:
                trace.append(record)
            for key, stats in checks.items():
                if key == "all" or filters[key]:
                    stats["passed"] += 1
                    if not same_relation:
                        stats["changed_pair_label"] += 1
                    if not same_meaning:
                        stats["nonparaphrase"] += 1
                    if same_relation and same_meaning:
                        stats["both_requirements"] += 1
            if not same_meaning or not same_relation:
                if not same_relation and filters["fuzzy"] and filters["hard"]:
                    failed.add(tuple(sorted((a, z))))
                continue
            key = tuple(words(a))
            if key in seen:
                continue
            seen.add(key)
            record["retained"] = True
            counts[e.kind] += 1
            groups.append((i, [e]))
    return groups, dict(
        unique_changed_rewrite_pairs_passing_both=len(failed),
        eligible_by_screen=checks,
        retained=counts,
    )
