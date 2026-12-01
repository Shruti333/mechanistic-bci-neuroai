"""Offline pipeline extension (separate from the poster's main analysis in run_analysis.py).

  python run_extension.py            # same subjects / folds / model settings as run_analysis.py

1. FES / orthosis command replay. Each held-out subject's cues (imagery and rest) are replayed in
   chronological order through the decoder trained without them; a safety-limited controller turns
   p(right) into "stimulate left / right / nothing". Compared: the decoder as is, with confidence
   calibration (temperature scaling on held-back training subjects), with a rest-vs-imagery gate
   (CSP+LDA), and both. Reports how often it would fire during rest periods (no imagery). No device, no patient: this tests the software chain only.
2. Decoder-performance drift forecaster (LSTM). Out-of-fold decoder outputs for every subject are
   used to forecast decoder accuracy over the next 5 trials, compared with simple baselines and
   cross-validated over subjects. EEGMMIDB has no fatigue ratings, so this is performance drift,
   not fatigue.
3. Safety stress test of the FES, orthosis and tDCS software limits (random inputs, faults, emergency
   stops). Says nothing about whether stimulation helps.
4. Simulated real-time closed loop (src/realtime_sim.py): each held-out subject's continuous recording is
   streamed through a causal filter, a 2 s window every 0.25 s goes through decoder + rest detector, and the
   outputs drive the FES controller, a graded orthosis-assist controller and a tDCS current request from
   the drift forecaster, all inside their safety limits. Simulation only: nothing is stimulated.

Writes results/extension.json and results/fig_fes_replay.png, fig_drift.png, fig_realtime.png.
"""
import argparse, json, os, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from mne.decoding import CSP

from run_analysis import (subject_list, seed_all, train_transformer, predict, residual, band_logpower, train_sae,
                          rank_units)
from src.data_loader_physio import load_eegbci_imagery, euclidean_align, EXCLUDED_SUBJECTS
from src.model import EEGTransformer
from src.realtime_sim import simulate_subject
from src.fes_controller import FESLimits, FESSettings, SafeFESController, check_fes_log
from src.drift_forecaster import future_accuracy, fit_drift_lstm, predict_drift
from src.safety_fuzz import fuzz_fes, fuzz_tdcs, fuzz_orthosis


def load_or_train(fold, Xn, tr, y, n_times, te_subj, args):
    """Reuse the fold model saved by run_analysis.py when it matches (same folds, settings and seed);
    otherwise train it here with the same seed, which gives the same model."""
    p = f"{args.out}/models/fold{fold + 1}.pt"
    cfg = {k: getattr(args, k) for k in ["epochs", "d_model", "n_layers", "frontend", "seed"]}
    if os.path.exists(p):
        ck = torch.load(p, weights_only=False)
        if ck["te_subjects"] == [int(s) for s in te_subj] and all(ck["config"].get(k) == v for k, v in cfg.items()):
            m = EEGTransformer(Xn.shape[1], n_times, n_classes=2, d_model=args.d_model, n_layers=args.n_layers,
                               dropout=0.3, frontend=args.frontend)
            m.load_state_dict(ck["state"]); m.eval()
            print(f"fold {fold + 1}: loaded {p}", flush=True)
            return m
    seed_all(args.seed + fold)
    return train_transformer(Xn[tr], y[tr], n_times, args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-109")
    ap.add_argument("--exclude", default=",".join(map(str, EXCLUDED_SUBJECTS)))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--l1", type=float, default=1e-3)
    ap.add_argument("--frontend", choices=["power", "raw"], default="power")
    ap.add_argument("--theta", type=float, default=0.7, help="pre-specified FES confidence threshold")
    ap.add_argument("--gamma", type=float, default=0.5, help="pre-specified rest-gate threshold on p(imagery)")
    ap.add_argument("--horizon", type=int, default=5, help="forecast decoder accuracy over the next N trials")
    ap.add_argument("--calib", type=int, default=5, help="first N trials per subject = calibration baseline")
    ap.add_argument("--theta-orth", type=float, default=0.6, help="pre-specified orthosis confidence threshold")
    ap.add_argument("--hop", type=float, default=0.25, help="real-time simulation: seconds between decisions")
    ap.add_argument("--no-realtime", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    seed_all(args.seed); os.makedirs(args.out, exist_ok=True)
    E = {"config": vars(args)}

    # ---------------- data: imagery + rest, chronological within subject
    subjects = subject_list(args.subjects, args.exclude)
    X, y, groups, info, times, onset = load_eegbci_imagery(subjects, with_rest=True)
    sfreq, ch = info["sfreq"], info["ch_names"]
    imag = y < 2
    XA = euclidean_align(X, groups, ref_mask=imag)  # alignment estimated from imagery trials, as in run_analysis

    # ---------------- out-of-fold decoder outputs for every trial (same folds/seeds as run_analysis)
    p_right = np.full(len(y), np.nan); sae_act = np.full(len(y), np.nan); fold_of = np.zeros(len(y), int)
    logit_d = np.full(len(y), np.nan)   # right-minus-left logit of the main decoder
    p_imag = np.full(len(y), np.nan)    # rest detector: p(any imagery vs rest)
    temps, rest_bacc = [], []
    infer_ms, fold_acc, fold_models = [], [], []
    gkf = GroupKFold(n_splits=args.folds)
    for fold, (tr_i, te_i) in enumerate(gkf.split(X[imag], y[imag], groups[imag])):
        te_subj = np.unique(groups[imag][te_i])
        tr = np.where(imag)[0][tr_i]
        te_all = np.where(np.isin(groups, te_subj))[0]  # held-out subjects' imagery AND rest trials
        mu = XA[tr].mean(axis=(0, 2), keepdims=True); sd = XA[tr].std()
        Xn = ((XA - mu) / sd).astype(np.float32)
        model = load_or_train(fold, Xn, tr, y, X.shape[2], te_subj, args)
        lo = predict(model, Xn[te_all])
        p_right[te_all] = torch.softmax(lo, 1)[:, 1].numpy(); logit_d[te_all] = (lo[:, 1] - lo[:, 0]).numpy()
        fold_of[te_all] = fold
        te_im = te_all[imag[te_all]]
        fold_acc.append(balanced_accuracy_score(y[te_im], (p_right[te_im] > 0.5).astype(int)))

        # --- confidence calibration (temperature scaling). Confidence on the decoder's own training data
        # is always overconfident, so: hold back 3 training subjects, train a copy without them, fit the
        # temperature on their trials, and apply it to the main decoder. Held-out subjects are never used.
        tr_subj = np.unique(groups[tr])
        cal_subj = np.random.default_rng(args.seed + fold).choice(tr_subj, 3, replace=False)
        cal = tr[np.isin(groups[tr], cal_subj)]; fit = tr[~np.isin(groups[tr], cal_subj)]
        seed_all(args.seed + fold + 100)
        inner = train_transformer(Xn[fit], y[fit], X.shape[2], args)
        lc = predict(inner, Xn[cal]); yc = torch.tensor(y[cal])
        Ts = np.exp(np.linspace(np.log(0.5), np.log(50), 200))
        nll = [torch.nn.functional.cross_entropy(lc / T, yc).item() for T in Ts]
        temps.append(float(Ts[int(np.argmin(nll))]))

        # --- rest detector: CSP+LDA, any imagery (1) vs rest (0), trained on training subjects only
        tr_all = np.where(np.isin(groups, tr_subj))[0]
        rd = Pipeline([("csp", CSP(n_components=6, log=True, rank="full")), ("lda", LinearDiscriminantAnalysis())])
        rd.fit(XA[tr_all], imag[tr_all].astype(int))
        p_imag[te_all] = rd.predict_proba(XA[te_all])[:, 1]
        rest_bacc.append(balanced_accuracy_score(imag[te_all].astype(int), (p_imag[te_all] >= 0.5).astype(int)))

        # single-trial inference latency (CPU)
        xt = torch.tensor(Xn[te_all[:1]])
        with torch.no_grad():
            for k in range(30):
                t0 = time.perf_counter(); model(xt); infer_ms.append((time.perf_counter() - t0) * 1e3)
        # SAE feature chosen on training subjects only (same rule as run_analysis)
        L = args.n_layers
        sae = train_sae(model, Xn[tr], L, args.l1, args.d_model, args.seed)
        with torch.no_grad():
            a_tr = sae.encode(residual(model, Xn[tr], L)).mean(1).numpy()
            a_te = sae.encode(residual(model, Xn[te_all], L)).mean(1).numpy()
        with torch.no_grad():
            alive = (sae.encode(residual(model, Xn[tr], L)) > 0).float().mean((0, 1)).numpy() > 1e-3
        f_star = int(rank_units(a_tr, y[tr], np.where(alive)[0])[0])
        fold_models.append(dict(model=model, mu=mu, sd=float(sd), temperature=temps[-1], rest_detector=rd,
                                te_subjects=[int(s) for s in te_subj]))
        sae_act[te_all] = a_te[:, f_star]
        print(f"fold {fold+1}: held-out bal. acc {fold_acc[-1]:.3f}, temperature {temps[-1]:.2f}, "
              f"rest detector bal. acc {rest_bacc[-1]:.3f}, SAE feature {f_star}", flush=True)
    E["decoder"] = dict(note="out-of-fold, retrained with run_analysis settings",
                        balanced_acc_folds=[float(a) for a in fold_acc],
                        balanced_acc_mean=float(np.mean(fold_acc)),
                        inference_ms_median=float(np.median(infer_ms)),
                        decision_time_after_cue_s=float(times[-1]))

    side = (p_right >= 0.5).astype(int)
    T_te = np.array([temps[f] for f in fold_of])
    p_right_cal = 1 / (1 + np.exp(-logit_d / T_te))
    conf_raw = np.maximum(p_right, 1 - p_right); conf_cal = np.maximum(p_right_cal, 1 - p_right_cal)

    def ece(p, yy, bins=10):
        c = np.maximum(p, 1 - p); ok = ((p >= 0.5).astype(int) == yy)
        e = np.digitize(c, np.linspace(0.5, 1, bins + 1)[1:-1])
        return float(sum(np.abs(ok[e == b].mean() - c[e == b].mean()) * (e == b).mean() for b in range(bins) if (e == b).any()))

    # ---------------- 1. FES / orthosis replay: 4 set-ups x threshold sweep
    gamma = args.gamma
    setups = {"raw": (conf_raw, False), "calibrated": (conf_cal, False),
              "rest gate": (conf_raw, True), "calibrated + rest gate": (conf_cal, True)}
    thetas = np.round(np.arange(0.5, 0.951, 0.05), 2)
    sweep = {}
    for name, (cf, gate) in setups.items():
        rates = {k: [] for k in ["correct", "wrong", "none", "rest_false"]}
        for th in thetas:
            per = {k: [] for k in rates}
            for s in subjects:
                m = (groups == s) & imag; r = (groups == s) & ~imag
                act = (cf[m] >= th) & ((p_imag[m] >= gamma) if gate else True)
                act_r = (cf[r] >= th) & ((p_imag[r] >= gamma) if gate else True)
                per["correct"].append(np.mean(act & (side[m] == y[m]))); per["wrong"].append(np.mean(act & (side[m] != y[m])))
                per["none"].append(np.mean(~act)); per["rest_false"].append(np.mean(act_r))
            for k2 in rates:
                rates[k2].append((float(np.mean(per[k2])), float(np.std(per[k2]))))
        sweep[name] = rates
    k = int(np.argmin(np.abs(thetas - args.theta)))
    # sequential replay of every cue (imagery AND rest periods, in time order) through the safety-limited controller
    lim = FESLimits(); replay = {}
    for name in ["raw", "calibrated + rest gate"]:
        gate = name != "raw"
        pr = p_right if name == "raw" else p_right_cal
        viol, n_blocked, cnt = [], 0, dict(correct=0, wrong=0, on_rest=0, n_imagery=0, n_rest=0)
        for s in subjects:
            idx = np.where(groups == s)[0]; idx = idx[np.argsort(onset[idx])]
            c = SafeFESController(lim, FESSettings(), theta=args.theta, gamma=gamma if gate else 0.0); log = []
            for i in idx:
                cmd = c.step(float(onset[i] + times[-1]), float(pr[i]), float(p_imag[i])); log.append(cmd)
                cnt["n_imagery" if imag[i] else "n_rest"] += 1
                if cmd["command"] != "none":
                    if not imag[i]: cnt["on_rest"] += 1
                    elif (cmd["command"] == "right") == (y[i] == 1): cnt["correct"] += 1
                    else: cnt["wrong"] += 1
                n_blocked += cmd["reason"] == "refractory"
            viol += check_fes_log(log, lim)
        replay[name] = dict(**cnt, blocked_by_refractory=int(n_blocked), safety_violations=len(viol))
    at = lambda nm: dict(correct_side=sweep[nm]["correct"][k], wrong_side=sweep[nm]["wrong"][k],
                         no_stim=sweep[nm]["none"][k], fire_on_rest=sweep[nm]["rest_false"][k])
    E["fes_replay"] = dict(
        setup="cue-paced; decision at end of the 0.5-2.5 s window after the cue; held-out subjects only",
        theta=args.theta, gamma=gamma, thresholds=thetas.tolist(),
        calibration=dict(method="temperature scaling fitted on 3 held-back training subjects per fold",
                         temperatures=temps, ece_raw=ece(p_right[imag], y[imag]), ece_calibrated=ece(p_right_cal[imag], y[imag])),
        rest_detector=dict(model="CSP(6)+LDA, imagery vs rest, training subjects only",
                           balanced_acc_folds=rest_bacc, balanced_acc_mean=float(np.mean(rest_bacc))),
        at_theta={nm: at(nm) for nm in setups}, at_theta_note="(mean, sd) across subjects",
        sweep={nm: {k2: [r[0] for r in v] for k2, v in sweep[nm].items()} for nm in setups},
        controller_replay=replay,
        limits=lim.__dict__, settings=FESSettings().__dict__,
        caveat="Offline software replay. No stimulator or patient; limits are placeholders for clinician-set values.")
    print(json.dumps(E["fes_replay"]["at_theta"], indent=1), E["fes_replay"]["calibration"], replay)

    # ---------------- 2. performance-drift forecaster
    c3, c4 = ch.index("C3"), ch.index("C4")
    bp = {b: band_logpower(X, sfreq, lo, hi) for b, (lo, hi) in dict(mu=(8, 13), beta=(13, 30)).items()}
    seqs, tgts, masks, run_mean, last_k, correct_all, subj_list = [], [], [], [], [], [], []
    for s in subjects:
        idx = np.where((groups == s) & imag)[0]; idx = idx[np.argsort(onset[idx])]
        correct = (side[idx] == y[idx]).astype(float)
        p_cued = np.where(y[idx] == 1, p_right[idx], 1 - p_right[idx])
        raw_f = np.stack([sae_act[idx], bp["mu"][idx, c3], bp["mu"][idx, c4], bp["beta"][idx, c3], bp["beta"][idx, c4]], 1)
        cal = raw_f[:args.calib]; raw_f = (raw_f - cal.mean(0)) / (cal.std(0) + 1e-6)   # causal: calibration trials only
        feats = np.column_stack([correct, p_cued, raw_f])
        tgt = future_accuracy(correct, args.horizon)
        mask = ~np.isnan(tgt); mask[:args.calib - 1] = False
        rm = np.cumsum(correct) / np.arange(1, len(correct) + 1)
        lk = np.array([correct[max(0, t - args.horizon + 1):t + 1].mean() for t in range(len(correct))])
        seqs.append(feats); tgts.append(tgt); masks.append(mask.astype(float)); run_mean.append(rm); last_k.append(lk)
        correct_all.append(correct); subj_list.append(s)
    # is there any within-session drift to forecast?
    slopes = [np.polyfit(np.linspace(0, 1, len(c)), c, 1)[0] for c in correct_all]
    tt = ttest_1samp(slopes, 0.0)

    meths = ["constant (train mean)", "running mean", f"last {args.horizon}", "ridge (no memory)", "LSTM"]
    mae = {m: np.zeros(len(subjects)) for m in meths}
    forecasts = {}   # subject -> [(time the forecast becomes available, predicted next-5 accuracy)] (out-of-fold)
    for tr_s, te_s in GroupKFold(n_splits=args.folds).split(np.zeros(len(subjects)), groups=np.array(subj_list)):
        const = np.mean(np.concatenate([tgts[i][masks[i] > 0] for i in tr_s]))
        Zr = lambda i: np.column_stack([seqs[i], run_mean[i], last_k[i]])
        ridge = Ridge(alpha=10.0).fit(np.concatenate([Zr(i)[masks[i] > 0] for i in tr_s]),
                                      np.concatenate([tgts[i][masks[i] > 0] for i in tr_s]))
        lstm = fit_drift_lstm([seqs[i] for i in tr_s], [tgts[i] for i in tr_s], [masks[i] for i in tr_s], seed=args.seed)
        for i in te_s:
            m = masks[i] > 0; t = tgts[i][m]
            preds = {"constant (train mean)": np.full(m.sum(), const), "running mean": run_mean[i][m],
                     f"last {args.horizon}": last_k[i][m], "ridge (no memory)": np.clip(ridge.predict(Zr(i)[m]), 0, 1),
                     "LSTM": predict_drift(lstm, seqs[i])[m]}
            for name, p in preds.items():
                mae[name][i] = np.mean(np.abs(p - t))
            s = subj_list[i]; idx = np.where((groups == s) & imag)[0]; idx = idx[np.argsort(onset[idx])]
            forecasts[s] = list(zip((onset[idx] + times[-1]).tolist(), predict_drift(lstm, seqs[i]).tolist()))
    best_base = min(meths[:-1], key=lambda m: mae[m].mean())
    w = wilcoxon(mae["LSTM"], mae[best_base])
    E["drift_forecaster"] = dict(
        target=f"decoder accuracy over the next {args.horizon} cued trials (out-of-fold decoder)",
        inputs="per trial: correct?, p(cued class), SAE feature f*, mu/beta log power at C3/C4 "
               f"(z-scored to the first {args.calib} calibration trials)",
        cv=f"{args.folds}-fold over subjects", metric="mean absolute error per subject",
        mae_mean={m: float(mae[m].mean()) for m in meths}, mae_sd={m: float(mae[m].std()) for m in meths},
        best_baseline=best_base, lstm_vs_best_baseline_wilcoxon_p=float(w.pvalue),
        within_session_trend=dict(mean_slope_accuracy_per_session=float(np.mean(slopes)), t=float(tt.statistic),
                                  p=float(tt.pvalue), note="slope of decoder correctness vs trial order (start->end)"),
        caveat="EEGMMIDB has no fatigue/attention ratings; this forecasts decoder performance only.")
    print(E["drift_forecaster"])

    # ---------------- 3. tDCS safety envelope (proposed)
    n_f, b_f = fuzz_fes(); n_t, b_t = fuzz_tdcs(); n_o, b_o = fuzz_orthosis()
    E["safety_stress_test"] = dict(fes_steps=n_f, fes_violations=len(b_f), tdcs_steps=n_t, tdcs_violations=len(b_t),
                                   orthosis_steps=n_o, orthosis_violations=len(b_o),
                                   tdcs_stats=fuzz_tdcs.stats,
                                   note="random requests incl. NaN/out-of-range, impedance faults, emergency stops; "
                                        "software limits only, not efficacy, not hardware")
    print(E["safety_stress_test"])

    # ---------------- 4. simulated real-time closed loop (held-out subjects, continuous recordings)
    RT, ex_trace = [], None
    if not args.no_realtime:
        for k, F in enumerate(fold_models):
            for s in F["te_subjects"]:
                r = simulate_subject(s, F["model"], F["mu"], F["sd"], F["temperature"], F["rest_detector"], X.shape[2],
                                     forecasts.get(s, []), theta_fes=args.theta, theta_orth=args.theta_orth,
                                     gamma=gamma, hop_s=args.hop, keep_trace=ex_trace is None)
                if ex_trace is None:
                    ex_trace = r.pop("trace")
                RT.append(r)
                print(f"real-time sim subject {s}: FES correct-only {r['fes_trials_correct_only']}/{r['n_imagery_trials']}, "
                      f"wrong {r['fes_trials_any_wrong']}, on rest {r['fes_on_rest']} in {r['rest_minutes']:.1f} min", flush=True)
        n_tr = np.array([r["n_imagery_trials"] for r in RT])
        frac = lambda key: np.array([r[key] for r in RT]) / np.maximum(n_tr, 1)
        rest_rate = np.array([r["fes_on_rest"] / max(r["rest_minutes"], 1e-9) for r in RT])
        win_bacc = np.array([0.5 * (r["window_right_correct"] / max(r["window_right"], 1)
                                    + r["window_left_correct"] / max(r["window_imagery"] - r["window_right"], 1)) for r in RT])
        lats = np.concatenate([r["fes_first_correct_latency_s"] for r in RT] or [np.zeros(0)])
        msd = lambda a: (float(np.nanmean(a)), float(np.nanstd(a)))
        E["realtime_sim"] = dict(
            setup=dict(stream="runs 4, 8, 12 of each held-out subject, back to back, 160 Hz",
                       filter="causal 4th-order Butterworth 8-30 Hz (no look-ahead); decoder was trained on offline zero-phase filtered epochs",
                       calibration="first 60 s of the stream, unlabelled: Euclidean-alignment matrix",
                       window_s=float(times[-1] - times[0]), hop_s=args.hop, smoothing="mean of the last 4 decisions (1 s)",
                       decoder="fold model that never saw the subject, temperature-calibrated", rest_gate_gamma=gamma,
                       fes_theta=args.theta, orthosis_theta=args.theta_orth,
                       tdcs_policy="request 0-1 mA as the LSTM forecast of next-5-trial accuracy falls from 0.6 to 0.4; "
                                   "placeholder policy, not a validated dosing rule; constant 5 kOhm impedance"),
            n_subjects=len(RT), stream_minutes_total=float(sum(r["stream_s"] for r in RT) / 60),
            n_decisions_total=int(sum(r["n_windows"] for r in RT)),
            window_balanced_acc=msd(win_bacc),
            window_note="decoder (raw argmax) on stream windows whose midpoint lies in a left/right cue period",
            fes_trials_correct_only=msd(frac("fes_trials_correct_only")),
            fes_trials_any_wrong=msd(frac("fes_trials_any_wrong")), fes_trials_none=msd(frac("fes_trials_none")),
            fes_false_activations_per_rest_min=msd(rest_rate),
            fes_latency_cue_to_first_correct_s_median=float(np.median(lats)) if len(lats) else None,
            orthosis_mean_level_correct=msd([r["orth_mean_level_correct"] for r in RT]),
            orthosis_mean_level_wrong=msd([r["orth_mean_level_wrong"] for r in RT]),
            orthosis_mean_level_rest=msd([r["orth_mean_level_rest"] for r in RT]),
            tdcs_mean_mA=msd([r["tdcs_mean_mA"] for r in RT]), tdcs_peak_mA=float(max(r["tdcs_peak_mA"] for r in RT)),
            step_latency_ms_median=float(np.median(np.concatenate([r["step_latency_ms"] for r in RT]))),
            safety_violations=dict(fes=int(sum(r["violations_fes"] for r in RT)),
                                   orthosis=int(sum(r["violations_orthosis"] for r in RT)),
                                   tdcs=int(sum(r["violations_tdcs"] for r in RT))),
            note="(mean, sd) across held-out subjects. Simulation: nothing is stimulated and the recorded EEG does not "
                 "respond to the simulated commands.",
            per_subject=[{k2: v for k2, v in r.items() if k2 not in ("step_latency_ms", "fes_first_correct_latency_s")} for r in RT])
        print({k2: v for k2, v in E["realtime_sim"].items() if k2 not in ("per_subject", "setup")}, flush=True)

    # ---------------- figures
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, nm in zip(axs, ["raw", "calibrated + rest gate"]):
        for key, lab, col in [("correct", "correct-side stimulation", "#2f6db5"), ("wrong", "wrong-side stimulation", "#c0392b"),
                              ("rest_false", "fires during rest", "#e67e22")]:
            mu_ = np.array([r[0] for r in sweep[nm][key]]); sd_ = np.array([r[1] for r in sweep[nm][key]])
            ax.plot(thetas, mu_, color=col, label=lab, marker="o", ms=3); ax.fill_between(thetas, mu_ - sd_, mu_ + sd_, color=col, alpha=.12)
        ax.axvline(args.theta, ls="--", color="grey"); ax.set_xlabel("Confidence threshold θ"); ax.set_ylim(0, 1)
        ax.set_title("Decoder as is" if nm == "raw" else f"Calibrated + rest gate (γ = {gamma})", fontsize=11)
    axs[0].set_ylabel("Fraction of trials (held-out subjects)"); axs[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_fes_replay.png", dpi=300); plt.close()

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for j, m in enumerate(meths):
        ax.bar(j, mae[m].mean(), color="#2f6db5" if m == "LSTM" else "#9aa5b1", width=.6)
        ax.scatter(np.full(len(subjects), j) + np.linspace(-.15, .15, len(subjects)), mae[m], s=8, color="k", zorder=3)
    ax.set_xticks(range(len(meths)), meths, rotation=25, ha="right"); ax.set_ylabel("MAE (next-5-trial accuracy)")
    ax.set_title("Drift forecast, held-out subjects\n" f"LSTM vs {best_base}: Wilcoxon p = {w.pvalue:.2g}", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_drift.png", dpi=300); plt.close()

    if ex_trace is not None:   # example: first held-out subject of fold 1, 90 s after calibration
        tr_ = ex_trace; t = tr_["t"]; m = (t >= 70) & (t <= 160)
        fig, axs = plt.subplots(4, 1, figsize=(10, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1, 1, .8]))
        for on, du, lb in tr_["events"]:
            if on + du < 70 or on > 160: continue
            col = {0: "#e67e22", 1: "#2f6db5", 2: "#ecf0f1"}[lb]
            for a2 in axs: a2.axvspan(max(on, 70), min(on + du, 160), color=col, alpha=.18 if lb < 2 else .5, lw=0)
            if lb < 2: axs[0].text(on + du / 2, 1.02, "L" if lb == 0 else "R", ha="center", fontsize=8, color=col)
        axs[0].plot(t[m], tr_["p_right_cal"][m], color="#2f6db5", label="p(right), calibrated")
        axs[0].plot(t[m], tr_["p_imagery"][m], color="#7f8c8d", label="p(imagery) (rest gate)")
        axs[0].axhline(args.theta, ls="--", color="#2f6db5", lw=.8); axs[0].axhline(1 - args.theta, ls="--", color="#e67e22", lw=.8)
        axs[0].set_ylim(0, 1.1); axs[0].legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
        f_ = m & tr_["fire"]
        axs[1].scatter(t[f_], np.where(tr_["fes_side"][f_] == "right", 1, -1), c=np.where(tr_["fes_side"][f_] == "right", "#2f6db5", "#e67e22"), s=18)
        axs[1].set_yticks([-1, 1], ["FES left", "FES right"]); axs[1].set_ylim(-1.6, 1.6)
        axs[2].plot(t[m], tr_["orth_level"][m], color="#8e44ad"); axs[2].axhline(0, color="k", lw=.5)
        axs[2].set_ylabel("orthosis assist\n(+ right / − left)", fontsize=9); axs[2].set_ylim(-1, 1)
        axs[3].plot(t[m], tr_["tdcs_mA"][m], color="#27ae60"); axs[3].set_ylabel("tDCS request\n(mA, simulated)", fontsize=9)
        axs[3].set_ylim(0, 2.1); axs[3].set_xlabel("Stream time (s)")
        axs[0].set_title("Simulated real-time loop, one held-out subject (orange = left cue, blue = right cue, grey = rest)", fontsize=10)
        fig.tight_layout(); fig.savefig(f"{args.out}/fig_realtime.png", dpi=300); plt.close()

    with open(f"{args.out}/extension.json", "w") as fh:
        json.dump(E, fh, indent=2)
    print(f"\nSaved {args.out}/extension.json, fig_fes_replay.png, fig_drift.png, fig_realtime.png")


if __name__ == "__main__":
    main()
