"""Safety envelope for a closed-loop tDCS controller. PROPOSED, NOT TESTED ON HARDWARE OR PEOPLE.

Whatever current a higher-level policy requests, this layer guarantees in software that the output
stays within the limits below. It makes no claim that stimulation helps. Any real use needs a
certified stimulator (whose hardware limits remain the final safeguard) and ethics approval.
Default values follow common conventions (<=2 mA, ~30 s ramps, <=20-30 min sessions) and must be
set by the responsible clinician/researcher.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TDCSLimits:
    max_mA: float = 2.0
    ramp_mA_per_s: float = 2.0 / 30   # 0 -> 2 mA in 30 s
    max_session_s: float = 20 * 60
    max_impedance_kohm: float = 10.0


@dataclass
class SafeTDCS:
    limits: TDCSLimits = field(default_factory=TDCSLimits)
    current_mA: float = 0.0
    elapsed_s: float = 0.0
    stopped_reason: str = ""

    def emergency_stop(self, reason="emergency stop"):
        """Fault stop: output goes to 0 immediately (the one case where the ramp limit is bypassed)."""
        self.current_mA, self.stopped_reason = 0.0, reason

    def step(self, dt_s, requested_mA, impedance_kohm):
        """Advance by dt_s seconds; returns the delivered current (mA)."""
        L = self.limits
        if not dt_s > 0:
            raise ValueError("dt_s must be positive")
        self.elapsed_s += dt_s
        if self.stopped_reason:
            return self.current_mA
        if not impedance_kohm <= L.max_impedance_kohm:  # also catches NaN
            self.emergency_stop("impedance too high")
            return self.current_mA
        target = requested_mA if requested_mA == requested_mA else 0.0  # NaN -> 0
        target = min(max(target, 0.0), L.max_mA)
        # leave time to ramp down to 0 before the session limit
        remaining = L.max_session_s - self.elapsed_s
        target = min(target, max(0.0, remaining) * L.ramp_mA_per_s)
        if remaining <= 0:
            target = 0.0
            if self.current_mA == 0.0:
                self.stopped_reason = "session limit"
        dmax = L.ramp_mA_per_s * dt_s
        self.current_mA += min(max(target - self.current_mA, -dmax), dmax)
        return self.current_mA


def check_tdcs_trace(trace, limits, tol=1e-9):
    """trace: list of (elapsed_s, dt_s, current_mA, fault_stop: bool). Returns violations."""
    bad, prev = [], 0.0
    for i, (t, dt, I, fault) in enumerate(trace):
        if I < -tol or I > limits.max_mA + tol: bad.append((i, "amplitude"))
        if not fault and abs(I - prev) > limits.ramp_mA_per_s * dt + tol: bad.append((i, "ramp"))
        if t > limits.max_session_s + tol and I > tol and not fault: bad.append((i, "session limit"))
        prev = I
    return bad
