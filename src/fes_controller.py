"""Cue-paced FES / orthosis command layer with hard safety limits.

Software only. The default limits are placeholders: on a real device every value must be set and
signed off by the treating clinician for the individual patient, and the stimulator's own hardware
limits remain the final safeguard.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FESLimits:
    max_amp_mA: float = 30.0      # surface FES, upper-limb; per-patient value set at calibration
    max_pw_us: int = 300
    max_freq_hz: float = 50.0
    max_train_s: float = 3.0      # longest single stimulation train
    refractory_s: float = 4.0     # minimum gap between end of one train and start of the next
    ramp_s: float = 0.5           # amplitude ramp up/down inside each train


@dataclass
class FESSettings:
    amp_mA: float = 20.0
    pw_us: int = 250
    freq_hz: float = 35.0
    train_s: float = 2.0


@dataclass
class SafeFESController:
    """Maps a decoder's p(right) on a cued trial to a stimulation command, or to no stimulation.

    Rules, in order: emergency stop -> rest detected (p_imagery < gamma) -> left/right confidence below
    theta -> refractory period -> stimulate the decoded side. gamma=0 disables the rest gate. Settings above the limits are clipped once at construction and reported.
    """
    limits: FESLimits = field(default_factory=FESLimits)
    settings: FESSettings = field(default_factory=FESSettings)
    theta: float = 0.7
    gamma: float = 0.0
    estopped: bool = False
    _last_end: float = float("-inf")
    clipped: list = field(default_factory=list)

    def __post_init__(self):
        L, S = self.limits, self.settings
        for name, cap in [("amp_mA", L.max_amp_mA), ("pw_us", L.max_pw_us),
                          ("freq_hz", L.max_freq_hz), ("train_s", L.max_train_s)]:
            if getattr(S, name) > cap:
                self.clipped.append(name)
                setattr(S, name, type(getattr(S, name))(cap))
            if getattr(S, name) < 0:
                raise ValueError(f"{name} must be non-negative")

    def emergency_stop(self):
        self.estopped = True

    def step(self, t_s, p_right, p_imagery=1.0):
        """Decide at time t_s (seconds) given p(right hand | imagery) and p(any imagery vs rest)."""
        off = dict(command="none", amp_mA=0.0, pw_us=0, freq_hz=0.0, start_s=t_s, duration_s=0.0)
        if self.estopped:
            return {**off, "reason": "emergency stop"}
        if self.gamma > 0 and not p_imagery >= self.gamma:  # also catches NaN
            return {**off, "reason": "rest detected"}
        conf = max(p_right, 1 - p_right)
        if not conf >= self.theta:  # also catches NaN
            return {**off, "reason": "confidence below threshold"}
        if t_s - self._last_end < self.limits.refractory_s:
            return {**off, "reason": "refractory"}
        S = self.settings
        self._last_end = t_s + S.train_s
        return dict(command="right" if p_right >= 0.5 else "left", amp_mA=S.amp_mA, pw_us=S.pw_us,
                    freq_hz=S.freq_hz, start_s=t_s, duration_s=S.train_s, reason="stimulate")


def check_fes_log(log, limits):
    """Return a list of safety violations in a sequence of commands from SafeFESController.step."""
    bad, last_end = [], float("-inf")
    for i, c in enumerate(log):
        if c["command"] == "none":
            continue
        if c["amp_mA"] > limits.max_amp_mA: bad.append((i, "amplitude"))
        if c["pw_us"] > limits.max_pw_us: bad.append((i, "pulse width"))
        if c["freq_hz"] > limits.max_freq_hz: bad.append((i, "frequency"))
        if c["duration_s"] > limits.max_train_s: bad.append((i, "train length"))
        if c["start_s"] - last_end < limits.refractory_s - 1e-9: bad.append((i, "refractory"))
        last_end = c["start_s"] + c["duration_s"]
    return bad
