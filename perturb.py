"""Controlled, aligned edits of sentence A. No model calls or gold labels."""

import re
from collections import Counter
from dataclasses import dataclass

# One span per substitution. The surrounding expression is a context condition.
SUBS = [
    (r"^What (?:will|would|could|might) (happen) if ", "occur"),
    (r"^What (happens) if ", "occurs"),
    (
        r"^(Why) (?:is|are|do|does|did|should|can|would|will|has|have|was|were) ",
        "For what reason",
    ),
    (
        r"\b(?:can|could|should|do|would) (?:I|we|you) (buy) (?:an? |the |my |this |some )",
        "purchase",
    ),
    (
        r"\b(?:can|could|should|do|would) (?:I|we|you) (purchase) (?:an? |the |my |this |some )",
        "buy",
    ),
    (
        r"\b(?:a|an|the) (?:best|easy|good|effective|simple|quickest|easiest|fastest) (way) to ",
        "method",
    ),
    (r"\b(?:ways|methods|steps) to (improve) (?:my|your|our) ", "enhance"),
    (r"\b(?:your|their) (views) (?:about|on) ", "opinions"),
    (r"\b(?:is|are|was|were) (located) (?:in|on|near) ", "situated"),
    (r"\b(?:is|are|was|were) (situated) (?:in|on|near) ", "located"),
    (r"\b(?:was|were) (built) (?:in|on|by|between|near|along) ", "constructed"),
    (r"\b(?:was|were) (founded) (?:in|by) ", "established"),
    (r"\b(?:was|were) (constructed) (?:in|on|by|between|near|along) ", "built"),
    (r"\b(moved) to [A-Z]", "relocated"),
    (r"\b(began) (?:in|on|with) ", "started"),
]
# Only singular past-tense agent questions with a short, definite object.
PART = dict(
    wrote="written",
    built="built",
    created="created",
    designed="designed",
    invented="invented",
    founded="founded",
    discovered="discovered",
    developed="developed",
    directed="directed",
    won="won",
    made="made",
)
PROTECTED = set(
    "not no never neither nor without only all each every none some any must might can cannot could should would will shall may if unless except before after more less most least than".split()
)


def words(s):
    return re.findall(r"\w+(?:['’.-]\w+)*", s.casefold())


def protected(s):
    # A necessary sanity check only. Dates, role binding and scope still need review.
    return Counter(
        w
        for w in words(s)
        if w in PROTECTED or any(c.isdigit() for c in w) or w.endswith(("n't", "n’t"))
    )


def title(s):
    return s[:1].upper() + s[1:]


def lower(s):
    return s[:1].lower() + s[1:]


@dataclass(frozen=True)
class Edit:
    parts: tuple
    out: tuple  # Indexed by original phrase id
    order: tuple
    kind: str
    rule: str

    @property
    def original(self):
        return " ".join(self.parts)

    @property
    def rewrite(self):
        return " ".join(self.out[j] for j in self.order)

    def record(self, ds, i):
        cuts = [
            len(" ".join(self.parts[:j]).split()) for j in range(1, len(self.parts))
        ]
        return [
            ds,
            i,
            cuts,
            self.kind,
            {str(j): b for j, (a, b) in enumerate(zip(self.parts, self.out)) if a != b},
            list(self.order),
        ]

    def check(self, source):
        if (
            self.original != source
            or not 3 <= len(self.parts) <= 6
            or len(self.parts) != len(self.out)
            or sorted(self.order) != list(range(len(self.parts)))
            or not all(t.strip() for t in (*self.parts, *self.out))
            or self.rewrite[-1] != source[-1]
            or protected(source) != protected(self.rewrite)
            or words(source) == words(self.rewrite)
        ):
            raise ValueError(self)
        if self.kind == "order" and Counter(words(source)) != Counter(
            words(self.rewrite)
        ):
            raise ValueError("Word content changed in order-only condition")


def split_span(text, lo, hi):
    a, b, c = text[:lo].strip(), text[lo:hi], text[hi:].strip()
    if a and c:
        return (a, b, c), 1
    if not a and " " in c:
        rest = c.split()
        mid = len(rest) // 2
        return (b, " ".join(rest[:mid]), " ".join(rest[mid:])), 0
    return None


def substitution(text):
    for pattern, replacement in SUBS:
        m = re.search(pattern, text)
        if m:
            return *m.span(1), replacement


def lexical(text):
    span = substitution(text)
    if span:
        lo, hi, replacement = span
        split = split_span(text, lo, hi)
        if split:
            parts, k = split
            out = list(parts)
            out[k] = replacement
            return Edit(
                parts,
                tuple(out),
                (0, 1, 2),
                "wording",
                text[lo:hi] + " -> " + replacement,
            )


def crossed(parts, changed, order, move, rule):
    # All three cells have exactly the same original boundaries.
    return [
        Edit(parts, changed, tuple(range(len(parts))), "wording", rule),
        Edit(parts, move(parts), order, "order", rule),
        Edit(parts, move(changed), order, "both", rule),
    ]


def conditional(q):
    # Only a trailing condition, never the 'if' of 'Do you know if ...?'
    m = re.fullmatch(
        r"(What (?:happens|(?:will|would|could|might) happen)|(?:Why|How|What) (?:is|are|do|does|did|should|can|would|will|has|have|was|were) .+?) (if .+)\?",
        q,
    )
    if (
        not m
        or q.lower().count(" if ") != 1
        or re.search(
            r"\b(know|wonder|check|ask|tell|whether|sure|decide|see|matter|care|determine|find out|even|only)\b",
            m[1],
            re.I,
        )
    ):
        return []
    if len(m[2].split()) < 3:
        return []
    span = substitution(q)
    if span and span[1] <= len(m[1]):
        lo, hi, replacement = span
        prefix = m[1][:lo].strip()
        suffix = m[1][hi:].strip()
        left = tuple(t for t in (prefix, q[lo:hi], suffix) if t)
        repl = list(left)
        repl[int(bool(prefix))] = replacement
        rule = q[lo:hi] + " -> " + replacement
    else:
        a, b = m[1].split(" ", 1)
        left = (a, b)
        repl = None
    parts = (*left, m[2] + "?")
    order = (len(left), *range(len(left)))

    def move(p):
        t = list(p)
        t[-1] = title(t[-1][:-1]) + ","
        t[0] = lower(t[0])
        t[-2] += "?"
        return tuple(t)

    if repl:
        return crossed(parts, (*repl, parts[-1]), order, move, "condition + " + rule)
    return [Edit(parts, move(parts), order, "order", "condition")]


def calendar(s):
    # Preserve the PAWS space before the period. No competing dates or complex clauses.
    first = re.fullmatch(r"In (\d{4}) , (.+) \.", s)
    last = re.fullmatch(r"(.+) in (\d{4}) \.", s)
    if not (first or last):
        return []
    year, body = first.groups() if first else (last[2], last[1])
    if len(body.split()) < 3 or re.search(
        r"[,.;:()\d]|\b(and|or|when|where|that|which|who|while|but|as|before|after|if|until|since|between|from then|during|by then)\b",
        body,
        re.I,
    ):
        return []
    # Split before a candidate finite verb so multiword names stay together.
    # This is a conservative template, not a full parser.
    predicate = re.search(
        r" (?:was|were|had|won|sent|first heard|took|opened|bought|became|defeated|merged|joined|signed|began|started|died|ended|left|arrived|returned|closed|moved|grew|lost|built|published|graduated|founded)\b",
        body,
    )
    if not predicate:
        return []
    a, b = body[: predicate.start()], body[predicate.start() + 1 :]
    initial = a.split()[0]
    common = {"the", "a", "an", "he", "she", "they", "it", "his", "her", "its", "their"}
    if not initial[0].isupper() and initial not in common:
        return []
    if first:
        parts = ("In " + year + " ,", a, b + " .")
        changed = ("In the year " + year + " ,", a, b + " .")

        def move(p):
            return (lower(p[0][:-2]) + " .", title(p[1]), p[2][:-2])

        order = (1, 2, 0)
    else:
        parts = (a, b, "in " + year + " .")
        changed = (a, b, "in the year " + year + " .")

        def move(p):
            return (
                lower(a) if initial.lower() in common else a,
                b + " .",
                title(p[2][:-2]) + " ,",
            )

        order = (2, 0, 1)
    return crossed(parts, changed, order, move, "year expansion + time position")


def passive(s):
    m = re.fullmatch(r"Who ([a-z]+) (the (?:[\w-]+ ){0,5}[a-zA-Z]+)\?", s)
    if (
        m
        and m[1] in PART
        and not m[2].endswith("s")
        and not re.search(
            r"\b(and|or|of|from|to|in|on|at|by|for|with|that|which|before|after)\b",
            m[2],
        )
    ):
        # "Who wrote the book?" -> "By whom was the book written?"
        return [
            Edit(
                ("Who", m[1], m[2] + "?"),
                ("By whom was", PART[m[1]] + "?", m[2]),
                (0, 2, 1),
                "voice",
                "agent question",
            )
        ]
    return []


def generate(text):
    s = " ".join(text.split())
    if not 4 <= len(s.split()) <= 40 or not re.fullmatch(r"[^.!?;:\"()\[\]]+[?.]", s):
        return []
    if s.endswith("?") and "," in s:
        return []
    edits = conditional(s) or calendar(s) or passive(s)
    if not edits:
        e = lexical(s)
        edits = [e] if e else []
    for e in edits:
        e.check(s)
    return edits
