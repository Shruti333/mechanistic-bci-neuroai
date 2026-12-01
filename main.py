"""Entry point: runs the full pipeline and prints a short summary.

  python main.py                 # main analysis (poster) + offline extension, subjects 1-20
  python main.py --skip-extension
  python main.py --quick         # 1-10 subjects, 3 folds, 15 epochs: checks everything runs (not for the poster)

  Stage                                   Script              Output
  1-6  decoding, SAE, patching, ablation  run_analysis.py     results/results.json, arrays.npz, 6 figures
  7    FES replay, drift forecaster,      run_extension.py    results/extension.json, 2 figures
       tDCS safety stress test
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
    if not args.skip_extension:
        run(["run_extension.py", "--out", out, *extra])
    summary(out)


if __name__ == "__main__":
    main()
