"""Query rewriting: the ONLY component the loop is allowed to change.

A rewrite strategy turns (history, current question) into a search query.
System A uses "current"; System B uses the fixed "last_pair" rewrite.
System C uses a learned selector that picks a strategy per turn. The selector
is trained only on train turns whose outcome was verified against Doc2Dial's
gold section (did this strategy put the gold section in the top 5?).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .retrieval import tokenize

PRONOUNS = {"it", "this", "that", "they", "them", "those", "these", "there", "its", "one", "he", "she"}
DEFAULT = "last_pair"


def _last(history, role):
    for r, u in reversed(history):
        if r == role:
            return u
    return ""


def _last_block(history, role):
    """All consecutive turns of `role` at the end of the history (agents often send 2 messages)."""
    block = []
    for r, u in reversed(history):
        if r == role:
            block.append(u)
        elif block:
            break
    return " ".join(reversed(block))


STRATEGIES = {
    "current":     lambda h, q: q,
    "prev_user":   lambda h, q: f"{_last(h, 'user')} {q}",
    "prev_agent":  lambda h, q: f"{_last_block(h, 'agent')} {q}",
    "last_pair":   lambda h, q: f"{_last(h, 'user')} {_last_block(h, 'agent')} {q}",
    "first_user":  lambda h, q: f"{next((u for r, u in h if r == 'user'), '')} {q}",
    "all_user":    lambda h, q: " ".join([u for r, u in h if r == "user"] + [q]),
    "last4":       lambda h, q: " ".join([u for _, u in h[-4:]] + [q]),
    "full":        lambda h, q: " ".join([u for _, u in h] + [q]),
}
NAMES = list(STRATEGIES)


def rewrite(ex, strategy: str) -> str:
    return STRATEGIES[strategy](ex.history, ex.utterance).strip()


# Turn metadata used as features. Both come from Doc2Dial annotations:
#   * DAS: the dialogue act of the CURRENT user turn (gold annotation). A deployed
#     system would not observe it and would need a dialogue-act classifier.
#   * DOMAINS: the site the conversation is about (dmv/ssa/va/studentaid). A deployed
#     help-desk bot embedded in one site would plausibly know it.
# `LearnedRewriter(features="deployable")` drops both (see the README and report).
N_TEXT_FEATURES = 10
DAS = ["query_condition", "query_solution", "response_positive", "response_negative"]
DOMAINS = ["dmv", "ssa", "va", "studentaid"]


def _jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def features(ex, top_current=None, top_default=None) -> np.ndarray:
    """Cheap per-turn features. top_* are the top-5 passage ids for the current-only
    query and the default rewrite (agreement = how much history changes the results)."""
    q = tokenize(ex.utterance)
    raw = ex.utterance.lower().split()
    pu, pa = tokenize(_last(ex.history, "user")), tokenize(_last_block(ex.history, "agent"))
    fu = tokenize(next((u for r, u in ex.history if r == "user"), ""))
    agree = len(set(top_current or []) & set(top_default or [])) / 5 if top_current else 0.0
    f = [
        min(ex.turn_index, 8) / 8,
        min(len(q), 20) / 20,
        float(len(q) <= 3),
        float(any(w.strip("?.,!") in PRONOUNS for w in raw)),
        float("?" in ex.utterance),
        _jac(q, pu), _jac(q, pa), _jac(q, fu),
        min(len(ex.history), 20) / 20,
        agree,
    ]
    f += [float(ex.da == d) for d in DAS] + [float(ex.domain == d) for d in DOMAINS]
    return np.array(f, dtype=np.float32)


class LearnedRewriter:
    """One logistic model per strategy: P(gold in top-5 | turn features, strategy).
    At inference it picks the most likely strategy, but only switches away from the
    default when the gain in predicted probability is above `switch_margin`."""

    def __init__(self, switch_margin: float = 0.05, C: float = 1.0, features: str = "full"):
        assert features in ("full", "deployable")
        self.margin, self.C, self.feature_set = switch_margin, C, features
        self.models: dict[str, LogisticRegression | float] = {}

    def _cols(self, X: np.ndarray) -> np.ndarray:
        # "deployable": only text/history/retrieval-agreement features (no gold dialogue
        # act, no domain label), i.e. what a live system can compute from the chat itself.
        return X[:, :N_TEXT_FEATURES] if getattr(self, "feature_set", "full") == "deployable" else X

    def fit(self, X: np.ndarray, hits: dict[str, np.ndarray]):
        X = self._cols(X)
        for s in NAMES:
            y = hits[s].astype(int)
            if y.min() == y.max():
                self.models[s] = float(y[0])
            else:
                self.models[s] = LogisticRegression(C=self.C, max_iter=2000).fit(X, y)
        return self

    def proba(self, X: np.ndarray) -> np.ndarray:
        X = self._cols(X)
        cols = []
        for s in NAMES:
            m = self.models[s]
            cols.append(np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1])
        return np.stack(cols, 1)

    def choose(self, X: np.ndarray) -> list[str]:
        P = self.proba(X)
        d = NAMES.index(DEFAULT)
        best = P.argmax(1)
        pick = np.where(P[np.arange(len(P)), best] - P[:, d] > self.margin, best, d)
        return [NAMES[i] for i in pick]
