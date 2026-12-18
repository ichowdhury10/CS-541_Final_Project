"""Promotion gate. Runs on the DEV split only; the test split is never used here."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .metrics import by_group, paired_bootstrap


@dataclass
class GateRule:
    min_gain_pts: float = 2.0      # follow-up Recall@5 must rise by at least this
    require_ci_above_zero: bool = True
    max_type_drop_pts: float = 1.0  # no question type may fall by more than this


@dataclass
class GateDecision:
    ship: bool
    gain_pts: float
    ci_low: float
    ci_high: float
    worst_type: str
    worst_type_change_pts: float
    per_type_change: dict
    reasons: list

    def to_dict(self):
        return asdict(self)


def run_gate(h_candidate, h_current, dev_followups, rule: GateRule = GateRule()) -> GateDecision:
    gain, lo, hi = paired_bootstrap(h_candidate, h_current, dev_followups)
    new = by_group(h_candidate, dev_followups, lambda e: e.da)
    old = by_group(h_current, dev_followups, lambda e: e.da)
    change = {k: round(new[k] - old[k], 2) for k in old}
    worst = min(change, key=change.get)
    reasons = []
    if gain < rule.min_gain_pts:
        reasons.append(f"gain {gain:.2f} < {rule.min_gain_pts} pts")
    if rule.require_ci_above_zero and lo <= 0:
        reasons.append(f"95% CI lower bound {lo:.2f} <= 0")
    if change[worst] < -rule.max_type_drop_pts:
        reasons.append(f"{worst} dropped {change[worst]:.2f} pts (> {rule.max_type_drop_pts})")
    return GateDecision(not reasons, round(gain, 2), round(lo, 2), round(hi, 2), worst,
                        change[worst], change, reasons or ["all checks passed"])
