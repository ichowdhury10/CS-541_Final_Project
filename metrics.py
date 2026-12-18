from __future__ import annotations

from collections import defaultdict

import numpy as np


def hits_at(ranked: list[list[str]], examples, k: int = 5) -> np.ndarray:
    return np.array([bool(set(r[:k]) & e.gold) for r, e in zip(ranked, examples)])


def mrr(ranked, examples, k: int = 10) -> float:
    out = []
    for r, e in zip(ranked, examples):
        rr = 0.0
        for i, p in enumerate(r[:k]):
            if p in e.gold:
                rr = 1 / (i + 1)
                break
        out.append(rr)
    return float(np.mean(out))


def by_group(hits: np.ndarray, examples, key) -> dict[str, float]:
    g = defaultdict(list)
    for h, e in zip(hits, examples):
        g[key(e)].append(h)
    return {k: 100 * float(np.mean(v)) for k, v in sorted(g.items())}


def paired_bootstrap(h_new: np.ndarray, h_old: np.ndarray, examples, n: int = 2000,
                     seed: int = 0) -> tuple[float, float, float]:
    """Delta in Recall@k points with a 95% CI, resampling whole dialogues."""
    dial = defaultdict(lambda: [0, 0, 0])
    for a, b, e in zip(h_new, h_old, examples):
        d = dial[e.dial_id]
        d[0] += a; d[1] += b; d[2] += 1
    D = np.array(list(dial.values()), dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(D), size=(n, len(D)))
    s = D[idx]                                   # n x dials x 3
    deltas = 100 * (s[..., 0].sum(1) - s[..., 1].sum(1)) / s[..., 2].sum(1)
    point = 100 * (D[:, 0].sum() - D[:, 1].sum()) / D[:, 2].sum()
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def ci(hits: np.ndarray, examples, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    return paired_bootstrap(hits, np.zeros_like(hits), examples, n, seed)
