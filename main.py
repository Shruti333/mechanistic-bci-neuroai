"""Entry point: runs the full pipeline and prints a short summary.

  python main.py                 # main analysis (poster) + offline extension, all usable subjects (104)
  python main.py --skip-extension
  python main.py --quick         # 1-10 subjects, 3 folds, 15 epochs: checks everything runs (not for the poster)

  Stage                                   Script              Output
  1-9  decoding, SAE, patching, ablation, run_analysis.py     results/results.json, arrays.npz, 8 figures
       superposition, feature consistency
       across folds, ICA artifact control
  10   FES replay, drift forecaster,      run_extension.py    results/extension.json, 3 figures
       safety stress test, simulated
       real-time closed loop
  +    layer-1 SAE (superposition check,  run_sae_layer1.py   results/sae_layer1.json, 1 figure
       feature, ablation)
  +    ablation variants, SAE fidelity,   run_mech_extras.py  results/mech_extras.json, 3 figures
       logit lens + per-head patching,
       feature dashboard
  +    retrain + reanalyse on ICA-       run_cleaned.py      results/cleaned.json, 2 figures
       cleaned data
       safety unit tests                  tests/test_safety.py
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=HERE, check=True)


def summary(out):
    r = json.load(open(os.path.join(out, "results.json")))
    d, f, p, a = r["decoding"], r["feature"], r["patching"], r["ablation"]
    print("\n================ SUMMARY (held-out subjects) ================")
    print(f"Data: {r['data']['n_subjects']} subjects, {r['data']['n_trials']} trials, left vs right fist imagery")
    print(f"Decoding (balanced acc, chance 0.50): transformer {d['transformer_mean']:.3f} +/- {d['transformer_sd']:.3f}"
          f" | CSP+LDA {d['csp_lda_mean']:.3f} +/- {d['csp_lda_sd']:.3f}")
    print(f"SAE feature {f['index']} (favours {f['favours']}): held-out AUC {f.get('auc_heldout_favoured', f['auc_heldout']):.2f}, "
          f"window {f['window_s'][0]:.2f}-{f['window_s'][1]:.2f} s, "
          f"rho(mu) C3 {f['rho_mu_C3']:+.2f} / C4 {f['rho_mu_C4']:+.2f}")
    print(f"Patching: layer {p['best_layer']}, {p['best_window_s'][0]:.2f}-{p['best_window_s'][1]:.2f} s recovers "
          f"{p['best_recovery_median']:.2f} of logit diff (control {p['control_recovery_median_same_slice']:.2f})")
    print(f"Ablation: feature drop {a['drop_feature']:.2f} vs controls {a['drop_controls_mean']:.2f} +/- {a['drop_controls_sd']:.2f}")
    sp = r.get("superposition")
    if sp:
        kb = sp["kbest_balanced_acc"]
        print(f"Superposition: selectivity median residual dims {sp['residual_dims_selectivity_median']:.3f} vs SAE features "
              f"{sp['sae_features_selectivity_median']:.3f}; k=1 unit decoding SAE {kb['sae'][0]:.3f} / residual {kb['residual'][0]:.3f}")
    fc = r.get("feature_consistency")
    if fc:
        print(f"Feature consistency over {len(fc['folds'])} folds: top electrode at edge in {fc['n_folds_top_electrode_edge']}, "
              f"topography similarity {fc['topography_similarity_mean']:.2f}, time-course similarity {fc['timecourse_similarity_mean']:.2f}")
    ac = r.get("artifact_control")
    if ac:
        print("ICA re-test, feature AUC raw -> cleaned: " + ", ".join(f"{a:.2f}->{b:.2f}" for a, b in zip(ac["feature_auc_raw"], ac["feature_auc_ica"])))
    l1p = os.path.join(out, "sae_layer1.json")
    if os.path.exists(l1p):
        l1 = json.load(open(l1p)); s1 = l1["superposition"]
        print(f"Layer-1 SAE: selectivity median residual {s1['residual_dims_selectivity_median']:.3f} vs SAE "
              f"{s1['sae_features_selectivity_median']:.3f}; feature {l1['feature']['index']} AUC "
              f"{l1['feature']['auc_heldout_favoured']:.2f}, ablation {l1['ablation']['drop_feature']:.2f} vs "
              f"{l1['ablation']['drop_controls_mean']:.2f} +/- {l1['ablation']['drop_controls_sd']:.2f}")
    mxp = os.path.join(out, "mech_extras.json")
    if os.path.exists(mxp):
        mx = json.load(open(mxp)); av = mx["ablation_variants"]
        print("Ablation variants (feature vs controls): " + ", ".join(
            f"{v} {av[v]['drop_feature']:.2f} vs {av[v]['drop_controls_mean']:.2f} +/- {av[v]['drop_controls_sd']:.2f}" for v in ["zero", "mean", "resample"]))
        print(f"SAE fidelity: CE recovered {mx['sae_fidelity']['ce_recovered']:.2f}, bal. acc {mx['sae_fidelity']['bacc_sae']:.3f} "
              f"(clean {mx['sae_fidelity']['bacc_clean']:.3f}); logit lens {mx['logit_lens']}")
    clp = os.path.join(out, "cleaned.json")
    if os.path.exists(clp):
        cl = json.load(open(clp))["decoding"]
        print(f"Trained on ICA-cleaned data: transformer {cl['transformer_mean']:.3f} +/- {cl['transformer_sd']:.3f} | "
              f"CSP+LDA {cl['csp_lda_mean']:.3f} +/- {cl['csp_lda_sd']:.3f}")
    ext = os.path.join(out, "extension.json")
    if os.path.exists(ext):
        e = json.load(open(ext)); fe = e["fes_replay"]; df = e["drift_forecaster"]
        for nm in ["raw", "calibrated + rest gate"]:
            fr = fe["at_theta"][nm]
            print(f"FES replay [{nm}] (theta {fe['theta']}): correct side {fr['correct_side'][0]:.2f}, "
                  f"wrong side {fr['wrong_side'][0]:.2f}, fires on rest {fr['fire_on_rest'][0]:.2f}")
        print(f"  calibration ECE {fe['calibration']['ece_raw']:.3f} -> {fe['calibration']['ece_calibrated']:.3f}; "
              f"rest detector bal. acc {fe['rest_detector']['balanced_acc_mean']:.3f}")
        print(f"Drift forecaster MAE: LSTM {df['mae_mean']['LSTM']:.3f} vs {df['best_baseline']} "
              f"{df['mae_mean'][df['best_baseline']]:.3f} (p={df['lstm_vs_best_baseline_wilcoxon_p']:.2f})")
        s = e["safety_stress_test"]
        print(f"Safety stress test: FES {s['fes_violations']} / tDCS {s['tdcs_violations']} violations "
              f"in {s['fes_steps'] + s['tdcs_steps']} random steps")
        rt = e.get("realtime_sim")
        if rt:
            print(f"Real-time sim ({rt['n_subjects']} subjects, {rt['stream_minutes_total']:.0f} min): window bal. acc "
                  f"{rt['window_balanced_acc'][0]:.3f}; FES correct-only {rt['fes_trials_correct_only'][0]:.2f}, any wrong "
                  f"{rt['fes_trials_any_wrong'][0]:.2f} of trials, {rt['fes_false_activations_per_rest_min'][0]:.2f} false/rest-min; "
                  f"step latency {rt['step_latency_ms_median']:.1f} ms; violations {rt['safety_violations']}")
    print("Model mechanisms != brain mechanisms: correspondences with EEG physiology are not causal claims about the brain.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fast check run; numbers are not for the poster")
    ap.add_argument("--skip-extension", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or ("results_quick" if args.quick else "results")
    extra = ["--subjects", "1-10", "--folds", "3", "--epochs", "15"] if args.quick else []
    run(["tests/test_safety.py"])
    run(["run_analysis.py", "--out", out, *extra])
    run(["run_sae_layer1.py", "--out", out])
    run(["run_mech_extras.py", "--out", out])
    run(["run_cleaned.py", "--out", out])
    if not args.skip_extension:
        run(["run_extension.py", "--out", out, *extra])
    summary(out)


if __name__ == "__main__":
    main()
