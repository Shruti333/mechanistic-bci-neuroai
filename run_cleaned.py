"""Train and analyse the models on ICA-cleaned data (adds to run_analysis.py; changes none of its numbers).

  python run_cleaned.py            # needs results/results.json (for settings and the uncleaned comparison)

run_analysis.py trains on uncleaned EEG and only re-tests the features on cleaned data. Here the
transformer AND the CSP+LDA baseline are retrained on ICA-cleaned data (same ICA, folds, seeds and
settings), and the interpretability analyses are repeated. Question: without eye/muscle-like
components, does decoding hold up, and does the selected feature move toward sensorimotor mu/beta?

Writes results/cleaned.json, fig_cleaned_comparison.png, fig_cleaned_features.png, models_clean/.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as Fn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from mne.decoding import CSP

from run_analysis import (subject_list, seed_all, train_transformer, predict, residual, band_logpower, train_sae,
                          feature_profile)
from run_mech_extras import replace_feature
from src.data_loader_physio import load_eegbci_imagery, ea_matrices, apply_ea, CENTRAL, EDGE
from src.interpretability import logit_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a0 = ap.parse_args()
    R0 = json.load(open(f"{a0.out}/results.json")); cfg = R0["config"]
    args = argparse.Namespace(**cfg)                      # identical settings to run_analysis
    subjects = subject_list(cfg["subjects"], cfg["exclude"])
    ica_log = {}
    X, y, groups, info, times = load_eegbci_imagery(subjects, clean="ica", ica_log=ica_log)
    sfreq, ch = info["sfreq"], info["ch_names"]
    # alignment estimated on the cleaned data itself; pseudo-inverse because ICA removal lowers the rank
    XA = apply_ea(X, groups, ea_matrices(X, groups, pinv=True)) if cfg["align"] == "ea" else X
    os.makedirs(f"{a0.out}/models_clean", exist_ok=True)
    L = cfg["n_layers"]
    bands = dict(mu=(8, 13), beta=(13, 30), mu_beta=(8, 30))
    bp = {b: band_logpower(X, sfreq, lo, hi) for b, (lo, hi) in bands.items()}

    acc_tf, acc_csp, folds, topo = [], [], [], []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=cfg["folds"]).split(X, y, groups)):
        mu = XA[tr].mean(axis=(0, 2), keepdims=True); sd = XA[tr].std()
        Xn = lambda idx: (XA[idx] - mu) / sd
        seed_all(cfg["seed"] + fold)
        model = train_transformer(Xn(tr), y[tr], X.shape[2], args)
        acc_tf.append(float(balanced_accuracy_score(y[te], predict(model, Xn(te)).argmax(1).numpy())))
        csp = Pipeline([("csp", CSP(n_components=6, log=True)), ("lda", LinearDiscriminantAnalysis())])
        csp.fit(XA[tr], y[tr]); acc_csp.append(float(balanced_accuracy_score(y[te], csp.predict(XA[te]))))
        torch.save(dict(state=model.state_dict(), mu=mu, sd=float(sd), te_subjects=np.unique(groups[te]).tolist(),
                        config=cfg, data="ICA-cleaned"), f"{a0.out}/models_clean/fold{fold + 1}.pt")
        # SAE + feature, same rule as run_analysis
        sae = train_sae(model, Xn(tr), L, cfg["l1"], cfg["d_model"], cfg["seed"])
        with torch.no_grad():
            ht = sae.encode(residual(model, Xn(tr), L)).numpy(); he = sae.encode(residual(model, Xn(te), L)).numpy()
        P = feature_profile(ht, y[tr], he, y[te], {b: v[te] for b, v in bp.items()}, ch)
        win = np.where(P["diff"] >= 0.5 * P["diff"].max())[0]
        tt = model.token_times(times)
        row = dict(fold=fold + 1, transformer=acc_tf[-1], csp_lda=acc_csp[-1], feature=P["f"], favours=P["favours"],
                   auc_heldout_favoured=P["auc_heldout_favoured"], window_s=[float(tt[win[0]]), float(tt[win[-1]])],
                   location_8_30Hz=P["loc"]["mu_beta"], location_mu=P["loc"]["mu"], location_beta=P["loc"]["beta"],
                   rho_mu_C3=float(P["rho"]["mu"][ch.index("C3")]), rho_mu_C4=float(P["rho"]["mu"][ch.index("C4")]),
                   rho_beta_C3=float(P["rho"]["beta"][ch.index("C3")]), rho_beta_C4=float(P["rho"]["beta"][ch.index("C4")]))
        topo.append(P["rho"]["mu_beta"]); folds.append(row)
        print(f"fold {fold+1} (cleaned): transformer {acc_tf[-1]:.3f} | CSP+LDA {acc_csp[-1]:.3f} | feature {P['f']} "
              f"({P['favours']}) AUC {P['auc_heldout_favoured']:.3f}, top {row['location_8_30Hz']['top_electrode']}", flush=True)

        if fold == 0:   # detailed analyses on fold 1, as in run_analysis / run_mech_extras
            f = P["f"]; cls = 1 if P["favours"] == "right" else 0; sign = 1 if cls == 1 else -1
            Xte = torch.tensor(Xn(te), dtype=torch.float32); Xtr_ = torch.tensor(Xn(tr), dtype=torch.float32)
            logits = predict(model, Xn(te)); pred = logits.argmax(1).numpy()
            idx = np.where((y[te] == cls) & (pred == cls))[0]; xa = Xte[idx]
            with torch.no_grad():
                ld0 = logit_diff(model(xa)).numpy(); h_tr = sae.encode(residual(model, Xn(tr), L))
            mean_act = ht.mean(1).mean(0)
            cands = [int(k) for k in np.argsort(np.abs(mean_act - mean_act[f])) if k != f and P["alive"][k]][:20]
            pick = np.random.default_rng(cfg["seed"]).integers(0, len(tr), len(idx))
            def variants(k):
                new = {"zero": torch.zeros(len(idx), len(tt)), "mean": h_tr[:, :, k].mean(0, keepdim=True).expand(len(idx), -1),
                       "resample": h_tr[pick, :, k]}
                return {v: float(np.mean(sign * (ld0 - replace_feature(model, sae, xa, L, k, n)))) for v, n in new.items()}
            ef, ec = variants(f), [variants(k) for k in cands]
            abl = {v: dict(drop_feature=ef[v], drop_controls_mean=float(np.mean([c[v] for c in ec])),
                           drop_controls_sd=float(np.std([c[v] for c in ec])),
                           z_vs_controls=float((ef[v] - np.mean([c[v] for c in ec])) / (np.std([c[v] for c in ec]) + 1e-12)))
                   for v in ef}
            abl.update(n_trials=int(len(idx)), baseline_logit_diff_mean=float(np.mean(sign * ld0)))
            with torch.no_grad():
                res = model(Xte, return_resid=True)[1]
            lens = {f"resid_{i}": float(balanced_accuracy_score(y[te], model.classifier(r.mean(1)).argmax(1).numpy()))
                    for i, r in enumerate(res)}
            a_te = P["a_te"][:, f]; hi, lo_ = a_te >= np.quantile(a_te, .8), a_te <= np.quantile(a_te, .2)
            fr = np.fft.rfftfreq(X.shape[-1], 1 / sfreq); band = (fr >= 6) & (fr <= 34)
            def spec(mask, chans):
                ci = [ch.index(c) for c in chans]
                return np.log((np.abs(np.fft.rfft(X[te][mask][:, ci], axis=-1)) ** 2).mean((0, 1)))[band]
            sp = {g: (spec(hi, c) - spec(lo_, c)).tolist() for g, c in [("central", CENTRAL), ("edge", EDGE)]}
            subj = groups[te]
            per_subj = [float(np.mean(a_te[(subj == s) & (y[te] == cls)][:, None] > a_te[(subj == s) & (y[te] != cls)][None]))
                        for s in np.unique(subj)]
            detail = dict(feature=f, ablation_variants=abl, logit_lens=lens,
                          n_subjects_auc_above_0_5=int(sum(v > 0.5 for v in per_subj)), n_subjects=len(per_subj),
                          spectrum_freqs=fr[band].tolist(), spectrum_hi_minus_lo=sp, tt=tt.tolist(),
                          tc_left=P["m_l"].tolist(), tc_right=P["m_r"].tolist())
            print("fold-1 detail (cleaned):", {k: v for k, v in detail.items() if k not in ("spectrum_freqs", "spectrum_hi_minus_lo", "tt", "tc_left", "tc_right")}, flush=True)

    raw = R0["decoding"]; rawc = R0["feature_consistency"]["folds"]
    nrem = [v["n_removed"] for v in ica_log.values()]
    C = dict(
        data="ICA-cleaned EEG (same ICA as the artifact re-test); EA estimated on the cleaned data (pseudo-inverse)",
        n_components_removed_median=float(np.median(nrem)),
        decoding=dict(transformer_mean=float(np.mean(acc_tf)), transformer_sd=float(np.std(acc_tf)),
                      csp_lda_mean=float(np.mean(acc_csp)), csp_lda_sd=float(np.std(acc_csp)),
                      transformer_folds=acc_tf, csp_lda_folds=acc_csp,
                      uncleaned_transformer_mean=raw["transformer_mean"], uncleaned_csp_lda_mean=raw["csp_lda_mean"]),
        folds=folds,
        n_folds_top_electrode_edge=int(sum(r["location_8_30Hz"]["top_is_edge"] for r in folds)),
        n_folds_edge_gt_central=int(sum(r["location_8_30Hz"]["edge_mean_abs_rho"] > r["location_8_30Hz"]["central_mean_abs_rho"] for r in folds)),
        uncleaned_n_folds_top_electrode_edge=R0["feature_consistency"]["n_folds_top_electrode_edge"],
        uncleaned_n_folds_edge_gt_central=R0["feature_consistency"]["n_folds_edge_gt_central"],
        fold1_detail=detail,
        caveat="ICA removal is imperfect (Fp1/Fp2 used as eye proxies; muscle threshold 0.8); residual artifact may remain.")
    json.dump(C, open(f"{a0.out}/cleaned.json", "w"), indent=2)
    print({k: v for k, v in C.items() if k not in ("folds", "fold1_detail")}, flush=True)

    # ---------------- figures
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.7))
    xs = np.arange(2)
    for j, (lab, a, col) in enumerate([("uncleaned", [raw["csp_lda_folds"], raw["transformer_folds"]], "#9aa5b1"),
                                       ("ICA-cleaned", [acc_csp, acc_tf], "#2f6db5")]):
        axs[0].bar(xs + (j - .5) * .36, [np.mean(v) for v in a], .36, yerr=[np.std(v) for v in a], color=col, capsize=4, label=lab)
    axs[0].axhline(.5, ls=":", color="#c0392b"); axs[0].set_xticks(xs, ["CSP+LDA", "Transformer"]); axs[0].set_ylim(.4, .8)
    axs[0].set_ylabel("Held-out balanced accuracy"); axs[0].legend(frameon=False, fontsize=9); axs[0].set_title("Decoding", fontsize=11)
    edge_r = [r["location_raw"]["edge_mean_abs_rho"] for r in rawc]; cen_r = [r["location_raw"]["central_mean_abs_rho"] for r in rawc]
    edge_c = [r["location_8_30Hz"]["edge_mean_abs_rho"] for r in folds]; cen_c = [r["location_8_30Hz"]["central_mean_abs_rho"] for r in folds]
    for k in range(len(folds)):
        axs[1].plot([0, 1], [edge_r[k] - cen_r[k], edge_c[k] - cen_c[k]], color="grey", marker="o", alpha=.7)
    axs[1].axhline(0, color="k", lw=.5); axs[1].set_xticks([0, 1], ["trained on\nuncleaned", "trained on\nICA-cleaned"])
    axs[1].set_ylabel("edge − central mean |ρ|"); axs[1].set_title("Where each fold's feature correlates", fontsize=11)
    for g, col in [("central", "#2f6db5"), ("edge", "#c0392b")]:
        axs[2].plot(detail["spectrum_freqs"], detail["spectrum_hi_minus_lo"][g], color=col, label=f"{g} electrodes")
    axs[2].axhline(0, color="k", lw=.5); axs[2].set_xlabel("Frequency (Hz)"); axs[2].set_ylabel("Δ log power (high − low)")
    axs[2].legend(frameon=False, fontsize=9); axs[2].set_title(f"Fold-1 feature {detail['feature']} (cleaned model)", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{a0.out}/fig_cleaned_comparison.png", dpi=300); plt.close()

    fig, axs = plt.subplots(1, len(folds), figsize=(2.4 * len(folds), 2.9))
    vl = max(np.nanmax(np.abs(t)) for t in topo)
    for k, r in enumerate(folds):
        im, _ = mne.viz.plot_topomap(topo[k], info, axes=axs[k], show=False, cmap="RdBu_r", vlim=(-vl, vl))
        axs[k].set_title(f"Fold {k+1}: f{r['feature']} ({r['favours']})\nAUC {r['auc_heldout_favoured']:.2f}", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=.7, label="ρ with 8–30 Hz power")
    fig.savefig(f"{a0.out}/fig_cleaned_features.png", dpi=300, bbox_inches="tight"); plt.close()
    print(f"Saved {a0.out}/cleaned.json, fig_cleaned_comparison.png, fig_cleaned_features.png")


if __name__ == "__main__":
    main()
