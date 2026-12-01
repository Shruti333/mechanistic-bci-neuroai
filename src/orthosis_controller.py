"""Continuous orthosis assist level from decoder output, with hard safety limits. SOFTWARE ONLY.

Unlike FES (on/off stimulation trains), an orthosis can give graded assistance. Each step the
controller turns calibrated decoder confidence into a target assist level for the decoded side
(0 = no assistance, 1 = the clinician-set maximum), then limits how fast the level may change.
All values are placeholders for clinician-set, per-patient limits; the device's own limits remain
the final safeguard.
"""
from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class OrthosisLimits:
    max_level: float = 1.0          # fraction of the clinician-set maximum assistance
    max_rate_per_s: float = 0.5     # level may change by at most 0.5 per second (no jerks)


@dataclass
class SafeOrthosisController:
    """Rules each step, in order: emergency stop -> rest detected (p_imagery < gamma) -> confidence below
    theta -> target = (conf - theta) / (1 - theta) on the decoded side, 0 on the other. Switching sides
    first ramps the current side to 0. The rate limit always applies, also when stopping (ramp down).
    """
    limits: OrthosisLimits = field(default_factory=OrthosisLimits)
    theta: float = 0.6
    gamma: float = 0.5
    level: float = 0.0
    side: str = "none"
    estopped: bool = False

    def emergency_stop(self):
        self.estopped = True

    def step(self, dt_s, p_right, p_imagery=1.0):
        L = self.limits
        if not dt_s > 0:
            raise ValueError("dt_s must be positive")
        target, want = 0.0, self.side
        ok = (not self.estopped and p_imagery == p_imagery and p_imagery >= self.gamma
              and p_right == p_right)  # NaN-safe
        if ok:
            conf = max(p_right, 1 - p_right)
            if conf >= self.theta:
                want = "right" if p_right >= 0.5 else "left"
                target = min(L.max_level, (conf - self.theta) / max(1e-9, 1 - self.theta))
        if want != self.side and self.level > 0:   # change side only through zero
            target = 0.0
        elif want != self.side:
            self.side = want
        target = min(max(target, 0.0), L.max_level)
        d = L.max_rate_per_s * dt_s
        self.level += min(max(target - self.level, -d), d)
        if self.level <= 1e-12:
            self.level = 0.0
            if self.side != want:
                self.side = want
        return dict(side=self.side if self.level > 0 else "none", level=self.level)


def check_orthosis_trace(trace, limits, tol=1e-9):
    """trace: list of (dt_s, level, side). Returns violations (level range, rate, side switch without 0)."""
    bad, prev_l, prev_s = [], 0.0, "none"
    for i, (dt, lvl, side) in enumerate(trace):
        if not (-tol <= lvl <= limits.max_level + tol) or math.isnan(lvl): bad.append((i, "level"))
        if abs(lvl - prev_l) > limits.max_rate_per_s * dt + tol: bad.append((i, "rate"))
        if side != "none" and prev_s != "none" and side != prev_s: bad.append((i, "side switch without zero"))
        prev_l, prev_s = lvl, side
    return bad
