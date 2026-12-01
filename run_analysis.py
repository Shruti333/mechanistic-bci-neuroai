"""End-to-end analysis for the poster. Every number on the poster comes from results/results.json.

  python run_analysis.py                    # subjects 1-20, 5-fold leave-subjects-out
  python run_analysis.py --subjects 1-40    # more data (slower, better)

Pipeline
  1. EEGMMIDB motor imagery runs 4/8/12, left fist (T1) vs right fist (T2), 8-30 Hz, 0.5-2.5 s after cue.
  2. Per-subject Euclidean alignment (label-free). Decoding: transformer (log band-power tokens) vs CSP+LDA baseline, GroupKFold over SUBJECTS (test subjects never seen in training).
  3. SAE on the residual stream of the fold-1 model. Feature chosen on TRAINING subjects, evaluated on held-out ones.
  4. Feature characterisation: class time course + correlation with mu/beta band power per electrode.
  5. Activation patching (layer x time window) right->left, with a same-class donor as control.
  6. Ablation of the chosen SAE feature vs 20 activation-matched control features.
"""
import argparse, json, os, random
import numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from scipy.stats import spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from mne.decoding import CSP

from src.data_loader_physio import load_eegbci_imagery, euclidean_align
from src.model import EEGTransformer
from src.sparse_autoencoder import SparseAutoencoder
from src.interpretability import patch_residual_windows, ablate_sae_feature, logit_diff


def parse_range(s):
    a, b = s.split("-") if "-" in s else (s, s)
    return list(range(int(a), int(b) + 1))


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def train_transformer(Xtr, ytr, n_times, args):
    model = EEGTransformer(Xtr.shape[1], n_times, n_classes=2, d_model=args.d_model,
                           n_layers=args.n_layers, dropout=0.3, frontend=args.frontend)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss()
    X, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
    import time
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(X))
        tot = 0.0
        for i in range(0, len(X), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = lossf(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        el = time.time() - t0
        print(f"  epoch {ep+1}/{args.epochs}  loss {tot/len(X):.4f}  "
              f"{el:.0f}s elapsed, ~{el/(ep+1)*(args.epochs-ep-1):.0f}s left in this fold", flush=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, bs=128):
    X = torch.tensor(X, dtype=torch.float32)
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


@torch.no_grad()
def residual(model, X, layer, bs=128):
    X = torch.tensor(X, dtype=torch.float32)
    return torch.cat([model(X[i:i + bs], return_resid=True)[1][layer] for i in range(0, len(X), bs)])


def band_logpower(X, sfreq, lo, hi):
    f = np.fft.rfftfreq(X.shape[-1], 1 / sfreq)
    P = np.abs(np.fft.rfft(X, axis=-1)) ** 2
    return np.log(P[..., (f >= lo) & (f < hi)].mean(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-20")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--l1", type=float, default=1e-3,
                    help="SAE sparsity. Chosen on fold 1 by reconstruction only: best FVE with mean L0 in 5-30 "
                         "(1e-3: FVE 0.90, L0 28; 3e-3: FVE 0.77, L0 11)")
    ap.add_argument("--frontend", choices=["power", "raw"], default="power",
                    help="power: learned log band-power tokens (~0.2 s windows); raw: one token per sample")
    ap.add_argument("--align", choices=["ea", "none"], default="ea",
                    help="ea: per-subject Euclidean alignment (label-free) before decoding")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    seed_all(args.seed)
    os.makedirs(args.out, exist_ok=True)
    R = {"config": vars(args)}

    # ---------------- 1. data
    subjects = parse_range(args.subjects)
    X, y, groups, info, times = load_eegbci_imagery(subjects)
    sfreq = info["sfreq"]
    # model + CSP see aligned data; electrode-level correlations (topomaps) use the raw X
    XA = euclidean_align(X, groups) if args.align == "ea" else X
    R["data"] = dict(dataset="PhysioNet EEGMMIDB v1.0.0 (Schalk et al., 2004)",
                     runs=[4, 8, 12], classes=["left fist imagery (T1)", "right fist imagery (T2)"],
                     n_subjects=len(subjects), n_trials=int(len(y)), n_left=int((y == 0).sum()),
                     n_right=int((y == 1).sum()), n_channels=int(X.shape[1]), sfreq=float(sfreq),
                     window_s=[float(times[0]), float(times[-1])], band_hz=[8, 30],
                     alignment="per-subject Euclidean alignment (He & Wu 2019), label-free"
                     if args.align == "ea" else "none")
    print(R["data"])

    # ---------------- 2. decoding, leave-subjects-out
    gkf = GroupKFold(n_splits=args.folds)
    acc_tf, acc_csp, keep = [], [], None
    pred_tf_all, pred_csp_all = np.zeros(len(y), int), np.zeros(len(y), int)
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        mu = XA[tr].mean(axis=(0, 2), keepdims=True); sd = XA[tr].std()
        Xn = (XA - mu) / sd  # global scale only, keeps relative channel power (needed for ERD)
        seed_all(args.seed + fold)
        model = train_transformer(Xn[tr], y[tr], X.shape[2], args)
        pred = predict(model, Xn[te]).argmax(1).numpy()
        acc_tf.append(balanced_accuracy_score(y[te], pred))
        csp = Pipeline([("csp", CSP(n_components=6, log=True)), ("lda", LinearDiscriminantAnalysis())])
        csp.fit(XA[tr], y[tr])
        pred_csp_all[te] = csp.predict(XA[te]); pred_tf_all[te] = pred
        acc_csp.append(balanced_accuracy_score(y[te], pred_csp_all[te]))
        print(f"fold {fold+1}: transformer {acc_tf[-1]:.3f} | CSP+LDA {acc_csp[-1]:.3f}")
        if fold == 0:
            keep = dict(model=model, tr=tr, te=te, Xn=Xn)
    R["decoding"] = dict(split=f"{args.folds}-fold leave-subjects-out (GroupKFold)",
                         metric="balanced accuracy", chance=0.5,
                         transformer_mean=float(np.mean(acc_tf)), transformer_sd=float(np.std(acc_tf)),
                         csp_lda_mean=float(np.mean(acc_csp)), csp_lda_sd=float(np.std(acc_csp)),
                         transformer_folds=[float(a) for a in acc_tf], csp_lda_folds=[float(a) for a in acc_csp],
                         confusion_transformer=confusion_matrix(y, pred_tf_all).tolist(),
                         confusion_csp_lda=confusion_matrix(y, pred_csp_all).tolist(),
                         confusion_note="rows = true (left, right), cols = predicted; pooled over held-out folds")

    model, tr, te, Xn = keep["model"], keep["tr"], keep["te"], keep["Xn"]
    L = args.n_layers  # SAE on the final residual stream
    tt = model.token_times(times)  # time (s) of each residual-stream token
    dt = float(tt[1] - tt[0])

    # ---------------- 3. SAE
    seed_all(args.seed)
    Rtr = residual(model, Xn[tr], L)
    tokens = Rtr.reshape(-1, Rtr.size(-1))
    scale = tokens.norm(dim=-1).mean().item()  # normalise so l1 is scale-free
    sae = SparseAutoencoder(d_model=args.d_model, expansion_factor=4)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    for ep in range(100):  # ~4800 steps; 30 epochs at batch 4096 was badly undertrained
        perm = torch.randperm(len(tokens))
        for i in range(0, len(tokens), 256):
            t = tokens[perm[i:i + 256]] / scale
            rec, h = sae(t)
            loss, _, _ = sae.compute_loss(t, rec, h, args.l1)
            opt.zero_grad(); loss.backward(); opt.step(); sae.normalize_decoder()
    # fold the scale into the SAE so it works on raw residuals
    with torch.no_grad():
        sae.b_dec.mul_(scale); sae.W_enc.div_(scale); sae.W_dec.mul_(scale)
    Rte = residual(model, Xn[te], L)
    with torch.no_grad():
        rec, h_te = sae(Rte)
        fve = 1 - ((Rte - rec) ** 2).sum() / ((Rte - Rte.mean((0, 1))) ** 2).sum()
        h_tr = sae.encode(Rtr)
    alive = (h_tr > 0).float().mean((0, 1)).numpy() > 1e-3
    R["model"] = dict(frontend=args.frontend, n_tokens=int(len(tt)), token_step_s=dt,
                      description=("temporal conv (25 samples) + spatial conv (40 filters) -> square -> "
                                   "0.2 s mean pool, 0.1 s step -> log = band-power tokens -> "
                                   f"{L}-layer transformer encoder, mean-pooled, linear readout")
                      if args.frontend == "power" else
                      f"linear channel projection per sample -> {L}-layer transformer encoder")
    R["sae"] = dict(layer=f"residual stream after layer {L} (final)", d_sae=sae.d_sae,
                    expansion=4, l1=args.l1,
                    fve_heldout=float(fve), mean_L0_heldout=float((h_te > 0).float().sum(-1).mean()),
                    alive_frac=float(alive.mean()))
    print(R["sae"])

    # choose feature on TRAINING subjects only
    a_tr = h_tr.mean(1).numpy(); a_te = h_te.mean(1).numpy()
    auc_tr = np.array([roc_auc_score(y[tr], a_tr[:, f]) if alive[f] else 0.5 for f in range(sae.d_sae)])
    f_star = int(np.argmax(np.abs(auc_tr - 0.5)))
    auc_te = roc_auc_score(y[te], a_te[:, f_star])
    favours = "right" if auc_tr[f_star] > 0.5 else "left"

    # top class-selective features (chosen on training subjects): right-minus-left activation over time, held-out
    top_f = [int(f) for f in np.argsort(-np.abs(auc_tr - 0.5))[:16]]
    H = h_te.numpy()
    D_top = (H[y[te] == 1].mean(0) - H[y[te] == 0].mean(0))[:, top_f].T  # (16 features, n_tokens)

    # time course on held-out subjects
    tc = h_te[:, :, f_star].numpy()
    m_r, m_l = tc[y[te] == 1].mean(0), tc[y[te] == 0].mean(0)
    diff = m_r - m_l if favours == "right" else m_l - m_r
    pk = int(np.argmax(diff)); win = np.where(diff >= 0.5 * diff[pk])[0]  # token indices

    # electrode pattern: correlation with mu / beta log power on held-out trials
    ch = info["ch_names"]
    rho = {}
    for name, (lo, hi) in dict(mu=(8, 13), beta=(13, 30)).items():
        bp = band_logpower(X[te], sfreq, lo, hi)
        rho[name] = np.array([spearmanr(a_te[:, f_star], bp[:, c])[0] for c in range(len(ch))])
    def top(r, k=5):
        o = np.argsort(-np.abs(r))[:k]; return [(ch[i], round(float(r[i]), 2)) for i in o]
    R["feature"] = dict(index=f_star, favours=favours, auc_train=float(auc_tr[f_star]),
                        auc_heldout=float(auc_te),
                        auc_heldout_favoured=float(auc_te if favours == "right" else 1 - auc_te),
                        auc_note="auc_* use right as positive class; *_favoured is oriented to the favoured class", peak_time_s=float(tt[pk]),
                        window_s=[float(tt[win[0]]), float(tt[win[-1]])],
                        rho_mu_top=top(rho["mu"]), rho_beta_top=top(rho["beta"]),
                        rho_mu_C3=float(rho["mu"][ch.index("C3")]), rho_mu_C4=float(rho["mu"][ch.index("C4")]),
                        rho_beta_C3=float(rho["beta"][ch.index("C3")]), rho_beta_C4=float(rho["beta"][ch.index("C4")]))
    print(R["feature"])

    # ---------------- 5. activation patching right -> left on held-out subjects
    logits_te = predict(model, Xn[te]); pred_te = logits_te.argmax(1).numpy()
    R_ok = np.where((y[te] == 1) & (pred_te == 1))[0]; L_ok = np.where((y[te] == 0) & (pred_te == 0))[0]
    rng = np.random.default_rng(args.seed); P = min(50, len(R_ok), len(L_ok) - 1)
    if P < 1:
        raise RuntimeError(f"Fold-1 model has {len(R_ok)} correct right / {len(L_ok)} correct left held-out "
                           "trials; need >=1 and >=2 for patching. Train longer (--epochs) or add subjects.")
    ci, ki = rng.choice(R_ok, P, replace=False), rng.choice(L_ok, P, replace=False)
    di = np.array([rng.choice(L_ok[L_ok != k]) for k in ki])  # same-class donor (control)
    T = lambda idx: torch.tensor(Xn[te][idx], dtype=torch.float32)
    # one window per token so every window is the same length (unequal windows bias recovery)
    rec_real, edges = patch_residual_windows(model, T(ci), T(ki), n_windows=len(tt))
    rec_ctrl, _ = patch_residual_windows(model, T(di), T(ki), x_ref=T(ci), n_windows=len(tt))
    med_real, med_ctrl = np.median(rec_real, -1), np.median(rec_ctrl, -1)
    bk, bw = np.unravel_index(np.argmax(med_real), med_real.shape)
    wt = [float(tt[e]) if e < len(tt) else float(tt[-1] + dt) for e in edges]  # token-centre times
    R["patching"] = dict(n_pairs=int(P), direction="clean=right-imagery trial, corrupted=left-imagery trial",
                         metric="recovery of logit difference (right-left); 1=full, 0=none",
                         control="donor = another left-imagery trial",
                         best_layer=int(bk), best_window_s=[wt[bw], wt[bw + 1]],
                         best_recovery_median=float(med_real[bk, bw]),
                         control_recovery_median_same_slice=float(med_ctrl[bk, bw]),
                         recovery_median=med_real.round(3).tolist(), control_median=med_ctrl.round(3).tolist(),
                         window_edges_s=wt)
    print(R["patching"])

    # ---------------- 6. SAE feature ablation vs matched controls
    cls = 1 if favours == "right" else 0
    idx_ok = np.where((y[te] == cls) & (pred_te == cls))[0]
    sign = 1 if cls == 1 else -1  # positive effect = pushes toward the other class
    xa = T(idx_ok)
    ld0, ld1 = ablate_sae_feature(model, sae, xa, L, f_star)
    eff_star = float(np.mean(sign * (ld0 - ld1))); flip_star = float(np.mean(np.sign(ld1) != np.sign(ld0)))
    mean_act = a_tr.mean(0)
    cands = [f for f in np.argsort(np.abs(mean_act - mean_act[f_star])) if f != f_star and alive[f]][:20]
    eff_ctrl, flip_ctrl = [], []
    for f in cands:
        c0, c1 = ablate_sae_feature(model, sae, xa, L, int(f))
        eff_ctrl.append(np.mean(sign * (c0 - c1))); flip_ctrl.append(np.mean(np.sign(c1) != np.sign(c0)))
    R["ablation"] = dict(n_trials=int(len(idx_ok)), feature=f_star,
                         target_logit_diff_baseline_mean=float(np.mean(sign * ld0)),
                         drop_feature=eff_star, drop_controls_mean=float(np.mean(eff_ctrl)),
                         drop_controls_sd=float(np.std(eff_ctrl)), flip_rate_feature=flip_star,
                         flip_rate_controls_mean=float(np.mean(flip_ctrl)),
                         n_controls=len(cands), control_rule="20 alive features closest in mean activation")
    print(R["ablation"])

    # ---------------- figures
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.bar([0, 1], [np.mean(acc_csp), np.mean(acc_tf)], yerr=[np.std(acc_csp), np.std(acc_tf)],
           color=["#9aa5b1", "#2f6db5"], capsize=5, width=0.6)
    for i, a in enumerate([acc_csp, acc_tf]):
        ax.scatter(np.full(len(a), i) + np.linspace(-.12, .12, len(a)), a, color="k", s=12, zorder=3)
    ax.axhline(0.5, ls="--", color="#c0392b"); ax.text(1.35, 0.505, "chance", color="#c0392b", fontsize=9)
    ax.set_xticks([0, 1], ["CSP+LDA\n(baseline)", "Transformer"]); ax.set_ylabel("Balanced accuracy\n(held-out subjects)")
    ax.set_ylim(0.35, 1.0); fig.tight_layout(); fig.savefig(f"{args.out}/fig_decoding.png", dpi=300); plt.close()

    fig = plt.figure(figsize=(10, 3.4)); gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1])
    ax = fig.add_subplot(gs[0]); ax.plot(tt, m_l, label="left fist", color="#e67e22")
    ax.plot(tt, m_r, label="right fist", color="#2f6db5")
    ax.axvspan(tt[win[0]], tt[win[-1]], color="grey", alpha=.15)
    ax.set_xlabel("Time after cue (s)"); ax.set_ylabel(f"Feature {f_star} activation"); ax.legend(frameon=False)
    ax.set_title(f"Held-out AUC ({favours}) = {auc_te if favours == 'right' else 1 - auc_te:.2f}", fontsize=11)
    lim = max(np.abs(rho["mu"]).max(), np.abs(rho["beta"]).max())
    for j, name in enumerate(["mu", "beta"]):
        a2 = fig.add_subplot(gs[j + 1])
        im, _ = mne.viz.plot_topomap(rho[name], info, axes=a2, show=False, cmap="RdBu_r", vlim=(-lim, lim))
        a2.set_title(f"{'μ 8–13' if name=='mu' else 'β 13–30'} Hz power ρ", fontsize=11)
    fig.colorbar(im, ax=fig.axes[1:], shrink=.7, label="Spearman ρ")
    fig.savefig(f"{args.out}/fig_sae_feature.png", dpi=300, bbox_inches="tight"); plt.close()

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    labels = [f"{wt[i]:.1f}" if i % 2 == 0 else "" for i in range(len(wt) - 1)]
    for a2, M, t in zip(axs, [med_real, med_ctrl], ["Patch right→left", "Control: left→left"]):
        im = a2.imshow(M, aspect="auto", cmap="viridis", vmin=min(0, M.min()), vmax=max(1e-6, med_real.max()))
        a2.set_xticks(range(len(labels)), labels, rotation=45); a2.set_xlabel("Token time (s)")
        a2.set_title(t, fontsize=11)
    axs[0].set_yticks(range(L + 1), ["embed"] + [f"layer {i}" for i in range(1, L + 1)])
    fig.colorbar(im, ax=axs, label="Median logit-diff recovery")
    fig.savefig(f"{args.out}/fig_patching.png", dpi=300, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.hist(eff_ctrl, bins=10, color="#9aa5b1", label="matched control features")
    ax.axvline(eff_star, color="#c0392b", lw=2.5, label=f"feature {f_star}")
    ax.set_xlabel("Drop in target logit difference"); ax.set_ylabel("# features"); ax.legend(frameon=False, fontsize=9, loc="center", bbox_to_anchor=(0.6, 0.62))
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_ablation.png", dpi=300); plt.close()

    # extra poster heatmaps: confusion matrices and top-feature x time class difference
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for a2, (name, P) in zip(axs, [("CSP+LDA", pred_csp_all), ("Transformer", pred_tf_all)]):
        C = confusion_matrix(y, P, normalize="true")
        a2.imshow(C, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a2.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", color="white" if C[i, j] > .5 else "black")
        a2.set_xticks([0, 1], ["left", "right"]); a2.set_yticks([0, 1], ["left", "right"])
        a2.set_xlabel("Predicted"); a2.set_title(name, fontsize=11)
    axs[0].set_ylabel("True (held-out subjects)")
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_confusion.png", dpi=300); plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.6))
    v = np.abs(D_top).max() or 1.0
    im = ax.imshow(D_top, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v,
                   extent=[tt[0] - dt / 2, tt[-1] + dt / 2, len(top_f) - .5, -.5])
    ax.set_yticks(range(len(top_f)), [("* " if f == f_star else "") + f"f{f} (AUC {auc_tr[f]:.2f})" for f in top_f], fontsize=8)
    ax.set_xlabel("Time after cue (s)"); ax.set_title("Top SAE features: right - left activation (held-out)", fontsize=11)
    fig.colorbar(im, ax=ax, label="activation difference (right - left)")
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_sae_heatmap.png", dpi=300); plt.close()

    np.savez(f"{args.out}/arrays.npz", times_tokens=tt, feature_tc_left=m_l, feature_tc_right=m_r,
             rho_mu=rho["mu"], rho_beta=rho["beta"], ch_names=np.array(ch), patch_real=med_real, patch_ctrl=med_ctrl,
             patch_edges_s=np.array(wt), ablation_controls=np.array(eff_ctrl), ablation_feature=eff_star,
             top_features=np.array(top_f), top_feature_diff=D_top, auc_train=auc_tr,
             acc_tf=np.array(acc_tf), acc_csp=np.array(acc_csp), y=y, pred_tf=pred_tf_all, pred_csp=pred_csp_all)

    with open(f"{args.out}/results.json", "w") as fh:
        json.dump(R, fh, indent=2)
    print(f"\nSaved {args.out}/results.json, arrays.npz and 6 figures.")


if __name__ == "__main__":
    main()
