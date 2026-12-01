"""Simulated real-time closed loop on continuous EEGMMIDB recordings. SOFTWARE SIMULATION ONLY.

For one held-out subject, the continuous recording (runs 4, 8, 12 back to back) is replayed as a stream:

  causal 8-30 Hz band-pass (4th-order Butterworth, sample by sample - no look-ahead)
  -> label-free calibration: Euclidean-alignment matrix from the first `cal_s` seconds of the stream
  -> every `hop_s` seconds, the last 2 s window goes through
       decoder (transformer, temperature-calibrated)  -> p(right)
       rest detector (CSP+LDA)                       -> p(imagery)
     both averaged over the last `smooth_n` windows
  -> SafeFESController (on/off trains), SafeOrthosisController (graded assist), SafeTDCS (current
     request from the drift forecaster, updated after each cued trial)

Nothing is stimulated and the recorded EEG is not affected by the simulated commands, so this tests
the timing, gating and safety logic of the loop, not any effect of stimulation.
"""
import time
import numpy as np
import torch
from scipy.signal import butter, sosfilt

from src.data_loader_physio import load_eegbci_continuous, ea_matrix
from src.fes_controller import FESLimits, FESSettings, SafeFESController, check_fes_log
from src.orthosis_controller import OrthosisLimits, SafeOrthosisController, check_orthosis_trace
from src.tdcs_safety import TDCSLimits, SafeTDCS, check_tdcs_trace


def tdcs_request(pred_acc, ref=0.6, span=0.2, max_req=1.0):
    """Pre-specified placeholder policy: request more current the further the forecast accuracy falls
    below `ref` (0 mA at >= ref, max_req at <= ref - span). Not a validated dosing rule."""
    if pred_acc != pred_acc:
        return 0.0
    return float(max_req * np.clip((ref - pred_acc) / span, 0.0, 1.0))


def simulate_subject(subject, model, mu, sd, temperature, rest_detector, n_times, forecasts,
                     theta_fes=0.7, theta_orth=0.6, gamma=0.5, hop_s=0.25, cal_s=60.0, smooth_n=4,
                     band=(8.0, 30.0), keep_trace=False):
    """forecasts: list of (time_s, predicted next-5 accuracy) for this subject's cued trials (out-of-fold).

    Returns a dict of per-subject counts / metrics (and the full time trace if keep_trace)."""
    data, fs, events = load_eegbci_continuous(subject)
    sos = butter(4, band, btype="band", fs=fs, output="sos")
    xf = sosfilt(sos, data, axis=1)                                   # causal
    n_cal = int(cal_s * fs)
    segs = np.stack([xf[:, i:i + n_times] for i in range(int(fs), n_cal - n_times, n_times)])
    W = ea_matrix(segs)                                               # label-free, first cal_s seconds only
    xa = (W @ xf).astype(np.float32)
    mu_c, sd_c = mu.reshape(-1, 1).astype(np.float32), np.float32(sd)

    hop = int(round(hop_s * fs))
    ends = np.arange(n_cal + n_times - 1, xf.shape[1], hop)          # window = samples (end-n_times, end]
    win = np.lib.stride_tricks.sliding_window_view(xa, n_times, axis=1)   # (C, n_samples-n_times+1, n_times)
    starts = ends - n_times + 1
    t_end = ends / fs
    t_mid = (ends - (n_times - 1) / 2) / fs

    # ground truth of each window = cue period covering its midpoint
    lab = np.full(len(ends), -1); trial = np.full(len(ends), -1)
    ev = sorted(events)
    for j, (on, du, lb) in enumerate(ev):
        m = (t_mid >= on) & (t_mid < on + du)
        lab[m], trial[m] = lb, j

    p_raw, p_cal, p_im = np.empty(len(ends)), np.empty(len(ends)), np.empty(len(ends))
    with torch.no_grad():
        for i in range(0, len(ends), 256):
            w = np.ascontiguousarray(win[:, starts[i:i + 256]].transpose(1, 0, 2))   # (B, C, T)
            lo = model(torch.from_numpy((w - mu_c) / sd_c))
            d = (lo[:, 1] - lo[:, 0]).numpy()
            p_raw[i:i + 256] = 1 / (1 + np.exp(-d)); p_cal[i:i + 256] = 1 / (1 + np.exp(-d / temperature))
            p_im[i:i + 256] = rest_detector.predict_proba(w.astype(np.float64))[:, 1]

    sm = lambda p: np.array([p[max(0, i - smooth_n + 1):i + 1].mean() for i in range(len(p))])
    pc_s, pi_s = sm(p_cal), sm(p_im)

    # per-step latency of one decision (single window: decoder + rest detector + controller)
    w1 = np.ascontiguousarray(win[:, starts[len(starts) // 2]])[None]
    lat = []
    c_tmp = SafeFESController(theta=theta_fes, gamma=gamma)
    with torch.no_grad():
        for r in range(20):
            t0 = time.perf_counter()
            l1 = model(torch.from_numpy((w1 - mu_c) / sd_c)); rest_detector.predict_proba(w1.astype(np.float64))
            c_tmp.step(1e6 + r * 10, float(torch.softmax(l1, 1)[0, 1]), 0.9)
            lat.append((time.perf_counter() - t0) * 1e3)

    # controllers, stepped in stream order
    fes = SafeFESController(FESLimits(), FESSettings(), theta=theta_fes, gamma=gamma)
    orth = SafeOrthosisController(OrthosisLimits(), theta=theta_orth, gamma=gamma)
    tdcs = SafeTDCS(TDCSLimits())
    fes_log, orth_tr, tdcs_tr = [], [], []
    fc = sorted(forecasts); fi = 0; req = 0.0
    side = np.empty(len(ends), object); level = np.empty(len(ends)); cur = np.empty(len(ends)); fire = np.zeros(len(ends), bool)
    for i in range(len(ends)):
        while fi < len(fc) and fc[fi][0] <= t_end[i]:
            req = tdcs_request(fc[fi][1]); fi += 1
        cmd = fes.step(float(t_end[i]), float(pc_s[i]), float(pi_s[i])); fes_log.append(cmd)
        fire[i] = cmd["command"] != "none"; side[i] = cmd["command"]
        o = orth.step(hop_s, float(pc_s[i]), float(pi_s[i])); orth_tr.append((hop_s, o["level"], o["side"]))
        level[i] = o["level"] * (1 if o["side"] == "right" else -1 if o["side"] == "left" else 0)
        cur[i] = tdcs.step(hop_s, req, 5.0); tdcs_tr.append((tdcs.elapsed_s, hop_s, cur[i], False))

    # ---- metrics
    im = lab <= 1
    im_tr = [j for j, e in enumerate(ev) if e[2] <= 1 and (trial == j).any()]
    hits = wrong = none = 0; lat_first = []
    for j in im_tr:
        m = trial == j; cue = ev[j][2]; on = ev[j][0]
        cs = [(t_end[i], side[i]) for i in np.where(m & fire)[0]]
        ok = [t for t, s_ in cs if (s_ == "right") == (cue == 1)]
        bad = [t for t, s_ in cs if (s_ == "right") != (cue == 1)]
        hits += bool(ok) and not bad; wrong += bool(bad); none += not cs
        if ok and not bad:
            lat_first.append(ok[0] - on)
    rest_min = (lab == 2).sum() * hop_s / 60
    cue_of = np.where(lab == 1, 1, -1)
    lv_correct = np.where(im, np.clip(level * cue_of, 0, None), np.nan)
    lv_wrong = np.where(im, np.clip(-level * cue_of, 0, None), np.nan)
    out = dict(subject=int(subject), n_windows=int(len(ends)), n_imagery_trials=len(im_tr),
               window_correct=int(((p_raw[im] >= 0.5).astype(int) == lab[im]).sum()), window_imagery=int(im.sum()),
               window_right=int((lab[im] == 1).sum()), window_right_correct=int(((p_raw[im] >= 0.5) & (lab[im] == 1)).sum()),
               window_left_correct=int(((p_raw[im] < 0.5) & (lab[im] == 0)).sum()),
               fes_trials_correct_only=int(hits), fes_trials_any_wrong=int(wrong), fes_trials_none=int(none),
               fes_on_rest=int((fire & (lab == 2)).sum()), rest_minutes=float(rest_min),
               fes_first_correct_latency_s=lat_first,
               orth_mean_level_correct=float(np.nanmean(lv_correct)), orth_mean_level_wrong=float(np.nanmean(lv_wrong)),
               orth_mean_level_rest=float(np.abs(level[lab == 2]).mean()) if (lab == 2).any() else float("nan"),
               tdcs_mean_mA=float(cur.mean()), tdcs_peak_mA=float(cur.max()),
               violations_fes=len(check_fes_log(fes_log, fes.limits)),
               violations_orthosis=len(check_orthosis_trace(orth_tr, orth.limits)),
               violations_tdcs=len(check_tdcs_trace(tdcs_tr, tdcs.limits)),
               step_latency_ms=lat, stream_s=float(xf.shape[1] / fs))
    if keep_trace:
        out["trace"] = dict(t=t_end, label=lab, p_right_cal=pc_s, p_imagery=pi_s, fire=fire, fes_side=side.astype(str),
                            orth_level=level, tdcs_mA=cur, events=ev)
    return out
