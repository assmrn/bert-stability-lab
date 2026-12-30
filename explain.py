"""Paired attribution with explicit phrase IDs. Unedited sentence is always visible."""

from math import comb
import numpy as np
import torch


def align(a, cuts, replacements, order):
    words = a.split()
    bounds = [0, *cuts, len(words)]
    if sorted(set(bounds)) != bounds or not 3 <= len(bounds) - 1 <= 10:
        raise ValueError(
            "Use 3 to 10 non-empty chunks with strictly increasing boundaries"
        )
    chunks = [" ".join(words[i:j]) for i, j in zip(bounds, bounds[1:])]
    ids = list(range(len(chunks)))
    order = order or ids
    if sorted(order) != ids or not set(replacements).issubset(map(str, ids)):
        raise ValueError("Each phrase must map exactly once")
    variant = [replacements.get(str(i), chunks[i]) for i in order]
    if not all(t.strip() for t in variant):
        raise ValueError("Empty aligned chunk")
    return chunks, variant, order


def exact_shap(values, n):
    """Shapley values for all 2^n subsets of n visible phrase groups."""
    result = np.zeros(n)
    for mask, score in enumerate(values):
        k = mask.bit_count()
        for j in range(n):
            if not mask & (1 << j):
                result[j] += (values[mask | (1 << j)] - score) / (n * comb(n - 1, k))
    return result


def encode(tokenizer, chunks, other, device):
    # Each whitespace-delimited phrase includes its original punctuation.
    text = " ".join(chunks)
    enc = tokenizer(text, other, return_offsets_mapping=True, return_tensors="pt")
    sequence = enc.sequence_ids()
    spans = enc.pop("offset_mapping")[0].tolist()
    if len(sequence) > 512:
        raise ValueError("Pair too long for BERT; do not silently truncate")
    start = 0
    groups = []
    for phrase in chunks:
        end = start + len(phrase)
        ids = [
            i
            for i, (l, r) in enumerate(spans)
            if sequence[i] == 0 and start <= l < r <= end
        ]
        if not ids:
            raise ValueError("Unmapped phrase")
        groups.append(ids)
        start = end + 1
    assert sum(map(len, groups)) == sequence.count(0)
    return enc.to(device), groups


def explain(model, tokenizer, chunks, other, steps=32, reference="mask"):
    enc, groups = encode(tokenizer, chunks, other, model.device)
    ids = enc.pop("input_ids")
    base = ids.clone()
    token = {"mask": tokenizer.mask_token_id, "pad": tokenizer.pad_token_id}[reference]
    n = len(groups)
    masked = ids.repeat(2**n, 1)
    for j, indices in enumerate(groups):
        base[:, indices] = token
        hidden = [m for m in range(2**n) if not m & (1 << j)]
        masked[np.ix_(hidden, indices)] = token

    def score(**inputs):
        batch = len(next(iter(inputs.values())))
        fixed = {k: v.expand(batch, -1) for k, v in enc.items()}
        return model(**inputs, **fixed).logits.softmax(-1)[:, 1]

    with torch.no_grad():
        values = (
            torch.cat([score(input_ids=row) for row in masked.split(32)])
            .cpu()
            .double()
            .numpy()
        )
        embed = model.get_input_embeddings()
        start = embed(base)
        diff = embed(ids) - start
    # Gauss-Legendre quadrature for Integrated Gradients along a straight path.
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    grad_sum = torch.zeros_like(start)
    for i in range(0, steps, 16):
        alpha = diff.new_tensor((nodes[i : i + 16] + 1) / 2)[:, None, None]
        weight = diff.new_tensor(weights[i : i + 16] / 2)
        x = (start + alpha * diff).requires_grad_(True)
        gradient = torch.autograd.grad(score(inputs_embeds=x), x, grad_outputs=weight)[
            0
        ]
        grad_sum += gradient.sum(0, keepdim=True)
    scores = (diff * grad_sum).sum(-1)[0]
    ig = np.array([scores[indices].sum().item() for indices in groups])
    shap = exact_shap(values, n)
    delta = values[-1] - values[0]
    if abs(shap.sum() - delta) > 1e-6:
        raise ArithmeticError("Shapley additivity failed")
    removal = np.array([values[-1] - values[-1 - (1 << j)] for j in range(n)])
    return dict(
        p=values[-1],
        base=values[0],
        ig=ig,
        shap=shap,
        ig_residual=abs(ig.sum() - delta),
        removal=removal,
    )


def compare(a, b):
    """Top-2 signed agreement, normalized mass overlap, and relative L1 similarity."""
    a, b = np.asarray(a), np.asarray(b)
    if min(np.count_nonzero(abs(x) > 1e-7) for x in [a, b]) < 2:
        return dict(top2=None, overlap=None, similarity=None)

    def top(x):
        return {
            (int(j), int(np.sign(x[j]))) for j in np.argsort(-abs(x), kind="stable")[:2]
        }

    x, y = a / abs(a).sum(), b / abs(b).sum()
    return dict(
        top2=len(top(a) & top(b)) / 2,
        overlap=float(1 - abs(x - y).sum() / 2),
        similarity=float(1 - abs(a - b).sum() / (abs(a).sum() + abs(b).sum())),
    )


def fuzzy(agreement, reference, threshold=0.2):
    """Illustrative Type-1 rule strengths. Apply only as a heuristic reference sensitivity check."""
    if agreement is None or reference is None:
        return {"decision": "insufficient evidence"}
    high = lambda x: float(np.clip((x - 0.5) / 0.4, 0, 1))
    h, r = high(agreement), high(reference)
    strengths = {"stable": min(h, r), "sensitive": min(1 - h, r), "uncertain": 1 - r}
    first, second, _ = sorted(strengths, key=strengths.get, reverse=True)
    decision = (
        first if strengths[first] - strengths[second] > threshold else "uncertain"
    )
    return dict(decision=decision, strengths=strengths)
