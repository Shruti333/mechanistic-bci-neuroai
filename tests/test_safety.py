"""Run with:  python -m pytest tests   (or)   python tests/test_safety.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fes_controller import FESLimits, FESSettings, SafeFESController
from src.tdcs_safety import SafeTDCS, TDCSLimits, check_tdcs_trace
from src.fes_controller import check_fes_log
from src.safety_fuzz import fuzz_fes, fuzz_tdcs, fuzz_orthosis
from src.orthosis_controller import OrthosisLimits, SafeOrthosisController, check_orthosis_trace


def test_fes_fuzz_no_violations():
    n, bad = fuzz_fes(); assert not bad, bad[:5]


def test_tdcs_fuzz_no_violations():
    n, bad = fuzz_tdcs(); assert not bad, bad[:5]


def test_fes_clips_settings_and_gates():
    c = SafeFESController(FESLimits(), FESSettings(amp_mA=99), theta=0.7)
    assert c.settings.amp_mA == 30.0 and "amp_mA" in c.clipped
    assert c.step(0.0, 0.6)["command"] == "none"          # low confidence
    assert c.step(0.0, 0.9)["command"] == "right"
    assert c.step(1.0, 0.05)["reason"] == "refractory"
    assert c.step(10.0, 0.05)["command"] == "left"
    c.emergency_stop(); assert c.step(50.0, 0.99)["command"] == "none"
    g = SafeFESController(theta=0.7, gamma=0.5)
    assert g.step(0.0, 0.99, p_imagery=0.2)["reason"] == "rest detected"
    assert g.step(0.0, 0.99, p_imagery=0.8)["command"] == "right"


def test_tdcs_ramp_cap_and_impedance_stop():
    d = SafeTDCS()
    assert abs(d.step(1.0, 5.0, 5.0) - 2.0 / 30) < 1e-12      # ramp-limited, cap 2 mA
    for _ in range(100): d.step(1.0, 5.0, 5.0)
    assert d.current_mA == 2.0
    assert d.step(1.0, 2.0, 50.0) == 0.0 and d.stopped_reason == "impedance too high"


def test_checkers_catch_violations():
    L = TDCSLimits()
    assert check_tdcs_trace([(1.0, 1.0, 2.5, False)], L)          # over max current
    assert check_tdcs_trace([(1.0, 1.0, 1.0, False)], L)          # ramp too fast
    assert not check_tdcs_trace([(1.0, 1.0, 0.0, True)], L)
    F = FESLimits(); on = dict(command="left", amp_mA=20, pw_us=250, freq_hz=35, duration_s=2.0)
    assert check_fes_log([{**on, "start_s": 0.0}, {**on, "start_s": 3.0}], F)   # refractory broken
    assert check_fes_log([{**on, "amp_mA": 31, "start_s": 0.0}], F)


def test_orthosis_fuzz_no_violations():
    n, bad = fuzz_orthosis(); assert not bad, bad[:5]


def test_orthosis_ramps_gates_and_switches_through_zero():
    c = SafeOrthosisController(theta=0.6, gamma=0.5)
    assert c.step(0.25, 0.99, 0.2)["level"] == 0.0                 # rest detected
    o = c.step(0.25, 0.99, 0.9); assert o["side"] == "right" and abs(o["level"] - 0.125) < 1e-12  # rate-limited
    for _ in range(10): o = c.step(0.25, 0.99, 0.9)
    assert o["level"] <= 1.0
    seen = [c.step(0.25, 0.01, 0.9) for _ in range(20)]
    sides = [s["side"] for s in seen]
    assert "none" in sides and sides[-1] == "left"                 # passed through zero before switching
    L = OrthosisLimits()
    assert check_orthosis_trace([(0.25, 0.5, "right")], L)          # jump too fast
    assert check_orthosis_trace([(0.25, 0.1, "right"), (0.25, 0.1, "left")], L)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("PASS", name)
