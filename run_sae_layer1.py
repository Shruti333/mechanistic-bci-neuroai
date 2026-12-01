"""SAE on the layer-1 residual stream (fold-1 model), to compare with the layer-2 SAE in run_analysis.py.

  python run_sae_layer1.py          # needs results/models/fold1.pt and results/results.json from run_analysis.py

Same SAE settings (256 features, L1 = 1e-3, batch 256, 100 epochs), same superposition check, same
feature-selection rule (training subjects only) and same ablation vs 20 activation-matched controls.
Writes results/sae_layer1.json and results/fig_superposition_layers.png.
"""
import argparse, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

from run_analysis import (subject_list, seed_all, residual, band_logpower, train_sae, rank_units, safe_auc,
                          feature_profile, kbest_curve, predict)
from src.data_loader_physio import load_eegbci_imagery, euclidean_align
from src.model import EEGTransformer
from src.interpretability import ablate_sae_feature


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--layer", type=int, default=1)
    args = ap.parse_args()
    R2 = json.load(open(f"{args.out}/results.json")); cfg = R2["config"]
    ck = torch.load(f"{args.out}/models/fold1.pt", weights_only=False)
    subjects = subject_list(cfg["subjects"], cfg["exclude"])
    X, y, groups, info, times = load_eegbci_imagery(subjects)
    sfreq, ch = info["sfreq"], info["ch_names"]
    XA = euclidean_align(X, groups) if cfg["align"] == "ea" else X
    tr, te = next(iter(GroupKFold(n_splits=cfg["folds"]).split(X, y, groups)))
    assert np.unique(groups[te]).tolist() == ck["te_subjects"], "fold-1 split does not match the saved model"
    Xn = lambda idx: (XA[idx] - ck["mu"]) / ck["sd"]
    model = EEGTransformer(X.shape[1], X.shape[2], n_classes=2, d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                           dropout=0.3, frontend=cfg["frontend"])
    model.load_state_dict(ck["state"]); model.eval()
    acc1 = R2["decoding"]["transformer_folds"][0]
    L, tt = args.layer, model.token_times(times)

    # ---- SAE on the layer-L residual stream
    sae = train_sae(model, Xn(tr), L, cfg["l1"], cfg["d_model"], cfg["seed"])
    Rtr, Rte = residual(model, Xn(tr), L), residual(model, Xn(te), L)
    with torch.no_grad():
        rec, h_te = sae(Rte); h_tr = sae.encode(Rtr)
        fve = float(1 - ((Rte - rec) ** 2).sum() / ((Rte - Rte.mean((0, 1))) ** 2).sum())
    bands = dict(mu=(8, 13), beta=(13, 30), mu_beta=(8, 30))
    bp = {b: band_logpower(X[te], sfreq, lo, hi) for b, (lo, hi) in bands.items()}
    P = feature_profile(h_tr.numpy(), y[tr], h_te.numpy(), y[te], bp, ch)
    alive = P["alive"]

    # ---- superposition check (same as run_analysis step 7)
    Z_res_tr, Z_res_te = Rtr.mean(1).numpy(), Rte.mean(1).numpy()
    pca = PCA(n_components=cfg["d_model"], random_state=0).fit(Z_res_tr)
    sel_res = np.array([abs(safe_auc(y[te], Z_res_te[:, d]) - 0.5) for d in range(Z_res_te.shape[1])])
    sel_sae = np.array([abs(safe_auc(y[te], P["a_te"][:, f]) - 0.5) for f in np.where(alive)[0]])
    ks = [1, 2, 4, 8, 16, 32, 64]
    curve = dict(residual=kbest_curve(Z_res_tr, y[tr], Z_res_te, y[te], ks),
                 pca=kbest_curve(pca.transform(Z_res_tr), y[tr], pca.transform(Z_res_te), y[te], ks),
                 sae=kbest_curve(P["a_tr"], y[tr], P["a_te"], y[te], ks, units=np.where(alive)[0]))
    Wd = sae.W_dec.detach().numpy(); Wd = Wd / np.linalg.norm(Wd, axis=1, keepdims=True); Wa = Wd[alive]
    cos = np.abs(Wa @ Wa.T)[np.triu_indices(len(Wa), 1)]
    c = (h_tr.numpy() ** 2).mean((0, 1))[alive][:, None] * Wa ** 2
    pr_dim = c.sum(0) ** 2 / (c ** 2).sum(0)

    # ---- ablation of the selected layer-L feature vs 20 activation-matched controls
    f = P["f"]; cls = 1 if P["favours"] == "right" else 0; sign = 1 if cls == 1 else -1
    pred = predict(model, Xn(te)).argmax(1).numpy()
    idx = np.where((y[te] == cls) & (pred == cls))[0]
    xa = torch.tensor(Xn(te)[idx], dtype=torch.float32)
    ld0, ld1 = ablate_sae_feature(model, sae, xa, L, f)
    mean_act = P["a_tr"].mean(0)
    cands = [k for k in np.argsort(np.abs(mean_act - mean_act[f])) if k != f and alive[k]][:20]
    eff_c = []
    for k in cands:
        c0, c1 = ablate_sae_feature(model, sae, xa, L, int(k)); eff_c.append(float(np.mean(sign * (c0 - c1))))
    win = np.where(P["diff"] >= 0.5 * P["diff"].max())[0]

    S = dict(layer=f"residual stream after layer {L}", fold=1, d_sae=sae.d_sae, l1=cfg["l1"], fve_heldout=fve,
             mean_L0_heldout=float((h_te > 0).float().sum(-1).mean()), alive_frac=float(alive.mean()),
             superposition=dict(
                 residual_dims_selectivity_median=float(np.median(sel_res)), residual_dims_selectivity_max=float(sel_res.max()),
                 sae_features_selectivity_median=float(np.median(sel_sae)), sae_features_selectivity_max=float(sel_sae.max()),
                 kbest_ks=ks, kbest_balanced_acc=curve, decoder_mean_abs_cos=float(cos.mean()),
                 random_mean_abs_cos=float(np.sqrt(2 / (np.pi * cfg["d_model"]))),
                 features_per_dim_median=float(np.median(pr_dim)), n_alive_features=int(alive.sum())),
             feature=dict(index=f, favours=P["favours"], auc_train=P["auc_train"], auc_heldout_favoured=P["auc_heldout_favoured"],
                          window_s=[float(tt[win[0]]), float(tt[win[-1]])], location_8_30Hz=P["loc"]["mu_beta"],
                          location_mu=P["loc"]["mu"], location_beta=P["loc"]["beta"],
                          rho_mu_C3=float(P["rho"]["mu"][ch.index("C3")]), rho_mu_C4=float(P["rho"]["mu"][ch.index("C4")])),
             ablation=dict(n_trials=int(len(idx)), target_logit_diff_baseline_mean=float(np.mean(sign * ld0)),
                           drop_feature=float(np.mean(sign * (ld0 - ld1))), drop_controls_mean=float(np.mean(eff_c)),
                           drop_controls_sd=float(np.std(eff_c)),
                           flip_rate_feature=float(np.mean(np.sign(ld1) != np.sign(ld0)))),
             note="Same fold-1 model, data and settings as the layer-2 SAE in results.json.")
    print(json.dumps(S, indent=1))
    json.dump(S, open(f"{args.out}/sae_layer1.json", "w"), indent=2)

    # ---- figure: layer 1 vs layer 2 superposition check
    arr = np.load(f"{args.out}/arrays.npz"); s2 = R2["superposition"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.6))
    for row, (lab, sr, ss, cv) in enumerate([(f"Layer {L}", sel_res, sel_sae, curve),
                                             ("Layer 2 (final)", arr["sel_res"], arr["sel_sae"], s2["kbest_balanced_acc"])]):
        bins = np.linspace(0, 0.25, 21)
        axs[row, 0].hist(sr, bins=bins, density=True, alpha=.6, color="#9aa5b1", label=f"residual dimensions (n={len(sr)})")
        axs[row, 0].hist(ss, bins=bins, density=True, alpha=.6, color="#2f6db5", label=f"SAE features (n={len(ss)})")
        axs[row, 0].set_ylabel(f"{lab}\ndensity"); axs[row, 0].legend(frameon=False, fontsize=8)
        for key, lb, col in [("sae", "SAE features", "#2f6db5"), ("residual", "residual dimensions", "#7f8c8d"),
                             ("pca", "PCA components", "#e67e22")]:
            axs[row, 1].plot(ks, cv[key], marker="o", color=col, label=lb)
        axs[row, 1].axhline(acc1, ls="--", color="k", lw=1); axs[row, 1].axhline(0.5, ls=":", color="#c0392b", lw=1)
        axs[row, 1].set_xscale("log", base=2); axs[row, 1].set_xticks(ks, [str(k) for k in ks]); axs[row, 1].set_ylim(0.45, 0.75)
        axs[row, 1].set_ylabel("Held-out bal. acc.")
    axs[0, 1].legend(frameon=False, fontsize=8, loc="lower right")
    axs[1, 0].set_xlabel("Class selectivity |AUC − 0.5| (held-out)")
    axs[1, 1].set_xlabel("k most selective units (chosen on training subjects)")
    axs[0, 1].text(ks[-1], acc1 + .006, "full model", ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_superposition_layers.png", dpi=300); plt.close()
    print(f"Saved {args.out}/sae_layer1.json and fig_superposition_layers.png")


if __name__ == "__main__":
    main()
