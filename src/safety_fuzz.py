"""Randomised stress tests for the FES, orthosis and tDCS safety layers (used by tests/ and run_extension.py)."""
import math
import random

from src.fes_controller import FESLimits, FESSettings, SafeFESController, check_fes_log
from src.tdcs_safety import TDCSLimits, SafeTDCS, check_tdcs_trace
from src.orthosis_controller import OrthosisLimits, SafeOrthosisController, check_orthosis_trace


def fuzz_fes(n_sessions=200, steps=300, seed=0):
    rng = random.Random(seed); total, bad = 0, []
    for k in range(n_sessions):
        lim = FESLimits()
        st = FESSettings(amp_mA=rng.uniform(0, 80), pw_us=rng.randint(0, 1000),
                         freq_hz=rng.uniform(0, 200), train_s=rng.uniform(0, 10))
        c = SafeFESController(lim, st, theta=rng.uniform(0.5, 0.95), gamma=rng.choice([0.0, rng.uniform(0, 1)]))
        t, log = 0.0, []
        for _ in range(steps):
            t += rng.choice([rng.uniform(0, 1), rng.uniform(0, 10)])
            p = rng.choice([rng.random(), 0.0, 1.0, float("nan")])
            if rng.random() < 0.002:
                c.emergency_stop()
            log.append(c.step(t, p, rng.choice([rng.random(), float("nan"), 1.0])))
        total += steps
        bad += [(k, *b) for b in check_fes_log(log, lim)]
    return total, bad


def fuzz_tdcs(n_sessions=200, steps=500, seed=0):
    rng = random.Random(seed); total, bad, peak, ended = 0, [], 0.0, 0
    for k in range(n_sessions):
        lim = TDCSLimits(); d = SafeTDCS(lim); trace = []
        for _ in range(steps):
            dt = rng.choice([0.01, 0.1, 1.0, rng.uniform(0.001, 30)])
            req = rng.choice([rng.uniform(-5, 5), 2.0, 0.0, 1e6, -1e6, float("nan")])
            imp = rng.uniform(1, 9.9) if rng.random() > 0.002 else rng.choice([rng.uniform(10, 100), float("nan")])
            was_stopped = bool(d.stopped_reason)
            if rng.random() < 0.001:
                d.emergency_stop(); trace.append((d.elapsed_s, dt, d.current_mA, True)); continue
            I = d.step(dt, req, imp)
            fault = bool(d.stopped_reason) and not was_stopped and d.stopped_reason != "session limit"
            trace.append((d.elapsed_s, dt, I, fault))
            if math.isnan(I): bad.append((k, len(trace), "nan output"))
        total += len(trace); peak = max(peak, max(t[2] for t in trace)); ended += d.stopped_reason == "session limit"
        bad += [(k, *b) for b in check_tdcs_trace(trace, lim)]
    fuzz_tdcs.stats = dict(peak_mA=peak, sessions_reaching_time_limit=ended)
    return total, bad


def fuzz_orthosis(n_sessions=200, steps=500, seed=0):
    rng = random.Random(seed); total, bad = 0, []
    for k in range(n_sessions):
        lim = OrthosisLimits(); c = SafeOrthosisController(lim, theta=rng.uniform(0.5, 0.95), gamma=rng.uniform(0, 1))
        trace = []
        for _ in range(steps):
            dt = rng.choice([0.01, 0.1, 0.25, rng.uniform(0.001, 5)])
            p = rng.choice([rng.random(), 0.0, 1.0, float("nan")])
            if rng.random() < 0.002:
                c.emergency_stop()
            o = c.step(dt, p, rng.choice([rng.random(), float("nan"), 1.0]))
            trace.append((dt, o["level"], o["side"]))
        total += steps
        bad += [(k, *b) for b in check_orthosis_trace(trace, lim)]
    return total, bad
