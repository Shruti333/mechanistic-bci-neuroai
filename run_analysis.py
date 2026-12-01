"""End-to-end analysis for the poster. Every number on the poster comes from results/results.json.

  python run_analysis.py                    # all usable subjects (1-109 minus 5 excluded), 5-fold leave-subjects-out
  python run_analysis.py --subjects 1-20    # smaller, faster run

Pipeline
  1. EEGMMIDB motor imagery runs 4/8/12, left fist (T1) vs right fist (T2), 8-30 Hz, 0.5-2.5 s after cue.
  2. Per-subject Euclidean alignment (label-free). Decoding: transformer (log band-power tokens) vs CSP+LDA baseline, GroupKFold over SUBJECTS (test subjects never seen in training).
  3. SAE on the residual stream of the fold-1 model. Feature chosen on TRAINING subjects, evaluated on held-out ones.
  4. Feature characterisation: class time course + correlation with mu/beta band power per electrode.
  5. Activation patching (layer x time window) right->left, with a same-class donor as control.
  6. Ablation of the chosen SAE feature vs 20 activation-matched control features.
  7. Superposition check (fold 1): is class information spread across many residual-stream dimensions
     but concentrated in a few SAE features?
  8. Feature consistency: the same feature-selection rule is repeated on all 5 folds (5 independently trained
     models and SAEs); topographies and time courses are compared.
  9. Artifact control: held-out subjects' data are re-cleaned with ICA (eye- and muscle-like components
     removed) and every fold's selected feature is re-tested on the cleaned data with the same model.
"""
import argparse, json, os, random, time
import numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from scipy.stats import spearmanr, pearsonr
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from mne.decoding import CSP

from src.data_loader_physio import (load_eegbci_imagery, ea_matrices, apply_ea, EXCLUDED_SUBJECTS,
                                    CENTRAL, EDGE)
from src.model import EEGTransformer
from src.sparse_autoencoder import SparseAutoencoder
from src.interpretability import patch_residual_windows, ablate_sae_feature, logit_diff


def parse_range(s):
    out = []
    for part in s.split(","):
        a, b = part.split("-") if "-" in part else (part, part)
        out += list(range(int(a), int(b) + 1))
    return out


def subject_list(spec, exclude):
    ex = set(parse_range(exclude)) if exclude else set()
    return [s for s in parse_range(spec) if s not in ex]


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def train_transformer(Xtr, ytr, n_times, args):
    model = EEGTransformer(Xtr.shape[1], n_times, n_classes=2, d_model=args.d_model,
                           n_layers=args.n_layers, dropout=0.3, frontend=args.frontend)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss()
    X, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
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
              f"{el:.0f}s elapsed, ~{el/(ep+1)*(args.epochs-ep-1):.0f}s left in this model", flush=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, bs=256):
    out = []
    for i in range(0, len(X), bs):
        out.append(model(torch.as_tensor(np.ascontiguousarray(X[i:i + bs]), dtype=torch.float32)))
    return torch.cat(out)


@torch.no_grad()
def residual(model, X, layer, bs=256):
    out = []
    for i in range(0, len(X), bs):
        out.append(model(torch.as_tensor(np.ascontiguousarray(X[i:i + bs]), dtype=torch.float32),
                         return_resid=True)[1][layer])
    return torch.cat(out)


def band_logpower(X, sfreq, lo, hi):
    f = np.fft.rfftfreq(X.shape[-1], 1 / sfreq)
    out = np.empty(X.shape[:2], np.float64)
    for i in range(0, len(X), 512):  # chunked: the full FFT of 4700 trials does not need to sit in memory
        P = np.abs(np.fft.rfft(X[i:i + 512], axis=-1)) ** 2
        out[i:i + 512] = np.log(P[..., (f >= lo) & (f < hi)].mean(-1))
    return out


def train_sae(model, Xtr, layer, l1, d_model, seed):
    """SAE on the residual stream at `layer`; returned with the normalisation scale folded in."""
    seed_all(seed)
    R = residual(model, Xtr, layer); tok = R.reshape(-1, R.size(-1))
    scale = tok.norm(dim=-1).mean().item()  # normalise so l1 is scale-free
    sae = SparseAutoencoder(d_model=d_model, expansion_factor=4)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    for _ in range(100):  # batch 256, 100 epochs (30 epochs at batch 4096 was badly undertrained)
        perm = torch.randperm(len(tok))
        for i in range(0, len(tok), 256):
            t = tok[perm[i:i + 256]] / scale
            rec, h = sae(t)
            loss, _, _ = sae.compute_loss(t, rec, h, l1)
            opt.zero_grad(); loss.backward(); opt.step(); sae.normalize_decoder()
    with torch.no_grad():
        sae.b_dec.mul_(scale); sae.W_enc.div_(scale); sae.W_dec.mul_(scale)
    return sae


def safe_auc(y, a):
    return roc_auc_score(y, a) if np.std(a) > 0 else 0.5


def rank_units(Z, y, units=None):
    """Order units by class selectivity on (training) data: |AUC - 0.5| first, then |Cohen's d|.

    The transformer separates its own training trials almost perfectly, so many units tie at AUC 0 or 1;
    the effect size breaks those ties deterministically instead of by index order.
    """
    units = np.arange(Z.shape[1]) if units is None else np.asarray(units)
    auc = np.array([abs(safe_auc(y, Z[:, u]) - 0.5) for u in units])
    a, b = Z[y == 1][:, units], Z[y == 0][:, units]
    d = np.abs(a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-12)
    return units[np.lexsort((-d, -np.round(auc, 6)))]


def feature_profile(h_tr, y_tr, h_te, y_te, bp_te, ch, f=None):
    """Select (on training subjects) or re-test a feature; held-out time course and electrode correlations.

    h_*: SAE activations (n, tokens, d_sae); bp_te: dict band -> (n_te, n_ch) log power of held-out trials.
    """
    a_tr, a_te = h_tr.mean(1), h_te.mean(1)
    alive = (h_tr > 0).mean((0, 1)) > 1e-3
    auc_tr = np.array([safe_auc(y_tr, a_tr[:, k]) if alive[k] else 0.5 for k in range(h_tr.shape[-1])])
    if f is None:
        f = int(rank_units(a_tr, y_tr, np.where(alive)[0])[0])
    fav = "right" if auc_tr[f] > 0.5 else "left"
    auc_te = safe_auc(y_te, a_te[:, f]); auc_fav = auc_te if fav == "right" else 1 - auc_te
    tc = h_te[:, :, f]; m_r, m_l = tc[y_te == 1].mean(0), tc[y_te == 0].mean(0)
    diff = m_r - m_l if fav == "right" else m_l - m_r
    rho = {b: np.array([spearmanr(a_te[:, f], bp[:, c])[0] if np.std(a_te[:, f]) > 0 else 0.0
                        for c in range(len(ch))]) for b, bp in bp_te.items()}
    ci, ei = [ch.index(c) for c in CENTRAL if c in ch], [ch.index(c) for c in EDGE if c in ch]
    loc = {b: dict(central_mean_abs_rho=float(np.nanmean(np.abs(r[ci]))),
                   edge_mean_abs_rho=float(np.nanmean(np.abs(r[ei]))),
                   top_electrode=ch[int(np.nanargmax(np.abs(r)))],
                   top_rho=float(r[int(np.nanargmax(np.abs(r)))]),
                   top_is_edge=ch[int(np.nanargmax(np.abs(r)))] in EDGE) for b, r in rho.items()}
    return dict(f=f, favours=fav, auc_tr=auc_tr, auc_train=float(auc_tr[f]), auc_te=float(auc_te),
                auc_heldout_favoured=float(auc_fav), m_l=m_l, m_r=m_r, diff=diff, rho=rho, loc=loc, alive=alive,
                a_tr=a_tr, a_te=a_te)


def kbest_curve(Ztr, ytr, Zte, yte, ks, units=None):
    """Held-out balanced accuracy of a logistic regression on the k most class-selective units (chosen on training)."""
    order = rank_units(Ztr, ytr, units)
    out = []
    for k in ks:
        if k > len(order):
            out.append(np.nan); continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(Ztr[:, order[:k]], ytr)
        out.append(float(balanced_accuracy_score(yte, clf.predict(Zte[:, order[:k]]))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-109")
    ap.add_argument("--exclude", default=",".join(map(str, EXCLUDED_SUBJECTS)),
                    help="subjects left out (recording irregularities); pass '' to keep all")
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
    ap.add_argument("--no-artifact-control", action="store_true", help="skip the ICA re-test (step 9)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    seed_all(args.seed)
    os.makedirs(args.out, exist_ok=True)
    R = {"config": vars(args)}

    # ---------------- 1. data
    subjects = subject_list(args.subjects, args.exclude)
    X, y, groups, info, times = load_eegbci_imagery(subjects)
    sfreq = info["sfreq"]; ch = info["ch_names"]
    # model + CSP see aligned data; electrode-level correlations (topomaps) use the raw X
    W_ea = ea_matrices(X, groups) if args.align == "ea" else None
    XA = apply_ea(X, groups, W_ea) if args.align == "ea" else X
    excluded = sorted(set(parse_range(args.subjects)) - set(subjects))
    R["data"] = dict(dataset="PhysioNet EEGMMIDB v1.0.0 (Schalk et al., 2004)",
                     runs=[4, 8, 12], classes=["left fist imagery (T1)", "right fist imagery (T2)"],
                     n_subjects=len(subjects), excluded_subjects=excluded,
                     exclusion_reason="recording irregularities commonly excluded in EEGMMIDB studies (pre-specified)",
                     n_trials=int(len(y)), n_left=int((y == 0).sum()),
                     n_right=int((y == 1).sum()), n_channels=int(X.shape[1]), sfreq=float(sfreq),
                     window_s=[float(times[0]), float(times[-1])], band_hz=[8, 30],
                     alignment="per-subject Euclidean alignment (He & Wu 2019), label-free"
                     if args.align == "ea" else "none")
    print(R["data"], flush=True)

    # artifact-control copy: same trials, eye/muscle ICA components removed. The EA matrices of the
    # uncleaned data are reused so the model sees the cleaned signal in the same aligned space.
    Xc = XAc = None; ica_log = {}
    if not args.no_artifact_control:
        Xc, yc, gc, _, _ = load_eegbci_imagery(subjects, clean="ica", ica_log=ica_log)
        assert np.array_equal(yc, y) and np.array_equal(gc, groups), "cleaned epochs differ from raw epochs"
        XAc = apply_ea(Xc, groups, W_ea) if args.align == "ea" else Xc

    # ---------------- 2. decoding, leave-subjects-out
    gkf = GroupKFold(n_splits=args.folds)
    acc_tf, acc_csp, folds = [], [], []
    pred_tf_all, pred_csp_all = np.zeros(len(y), int), np.zeros(len(y), int)
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        mu = XA[tr].mean(axis=(0, 2), keepdims=True); sd = XA[tr].std()
        seed_all(args.seed + fold)
        model = train_transformer((XA[tr] - mu) / sd, y[tr], X.shape[2], args)
        pred = predict(model, (XA[te] - mu) / sd).argmax(1).numpy()
        acc_tf.append(balanced_accuracy_score(y[te], pred))
        csp = Pipeline([("csp", CSP(n_components=6, log=True)), ("lda", LinearDiscriminantAnalysis())])
        csp.fit(XA[tr], y[tr])
        pred_csp_all[te] = csp.predict(XA[te]); pred_tf_all[te] = pred
        acc_csp.append(balanced_accuracy_score(y[te], pred_csp_all[te]))
        print(f"fold {fold+1}: transformer {acc_tf[-1]:.3f} | CSP+LDA {acc_csp[-1]:.3f}", flush=True)
        folds.append(dict(model=model, tr=tr, te=te, mu=mu, sd=sd))
        os.makedirs(f"{args.out}/models", exist_ok=True)  # reused by run_extension.py (same folds and seeds)
        torch.save(dict(state=model.state_dict(), mu=mu, sd=float(sd), te_subjects=np.unique(groups[te]).tolist(),
                        config={k: getattr(args, k) for k in ["epochs", "d_model", "n_layers", "frontend", "align", "seed"]}),
                   f"{args.out}/models/fold{fold + 1}.pt")
    R["decoding"] = dict(split=f"{args.folds}-fold leave-subjects-out (GroupKFold)",
                         metric="balanced accuracy", chance=0.5,
                         transformer_mean=float(np.mean(acc_tf)), transformer_sd=float(np.std(acc_tf)),
                         csp_lda_mean=float(np.mean(acc_csp)), csp_lda_sd=float(np.std(acc_csp)),
                         transformer_folds=[float(a) for a in acc_tf], csp_lda_folds=[float(a) for a in acc_csp],
                         confusion_transformer=confusion_matrix(y, pred_tf_all).tolist(),
                         confusion_csp_lda=confusion_matrix(y, pred_csp_all).tolist(),
                         confusion_note="rows = true (left, right), cols = predicted; pooled over held-out folds")

    model, tr, te = folds[0]["model"], folds[0]["tr"], folds[0]["te"]
    Xn = lambda idx, k=0, src=None: ((XA if src is None else src)[idx] - folds[k]["mu"]) / folds[k]["sd"]
    L = args.n_layers  # SAE on the final residual stream
    tt = model.token_times(times)  # time (s) of each residual-stream token
    dt = float(tt[1] - tt[0])

    # ---------------- 3. SAE (fold 1)
    sae = train_sae(model, Xn(tr), L, args.l1, args.d_model, args.seed)
    Rtr = residual(model, Xn(tr), L); Rte = residual(model, Xn(te), L)
    with torch.no_grad():
        rec, h_te = sae(Rte)
        fve = 1 - ((Rte - rec) ** 2).sum() / ((Rte - Rte.mean((0, 1))) ** 2).sum()
        h_tr = sae.encode(Rtr)
    R["model"] = dict(frontend=args.frontend, n_tokens=int(len(tt)), token_step_s=dt,
                      description=("temporal conv (25 samples) + spatial conv (40 filters) -> square -> "
                                   "0.2 s mean pool, 0.1 s step -> log = band-power tokens -> "
                                   f"{L}-layer transformer encoder, mean-pooled, linear readout")
                      if args.frontend == "power" else
                      f"linear channel projection per sample -> {L}-layer transformer encoder")

    # ---------------- 4. feature chosen on TRAINING subjects only, characterised on held-out ones
    bands = dict(mu=(8, 13), beta=(13, 30), mu_beta=(8, 30))
    bp_raw = {b: band_logpower(X, sfreq, lo, hi) for b, (lo, hi) in bands.items()}
    P1 = feature_profile(h_tr.numpy(), y[tr], h_te.numpy(), y[te], {b: v[te] for b, v in bp_raw.items()}, ch)
    f_star, favours, auc_tr, alive = P1["f"], P1["favours"], P1["auc_tr"], P1["alive"]
    a_tr = P1["a_tr"]; m_l, m_r, diff, rho = P1["m_l"], P1["m_r"], P1["diff"], P1["rho"]
    R["sae"] = dict(layer=f"residual stream after layer {L} (final)", d_sae=sae.d_sae,
                    expansion=4, l1=args.l1,
                    fve_heldout=float(fve), mean_L0_heldout=float((h_te > 0).float().sum(-1).mean()),
                    alive_frac=float(alive.mean()))
    print(R["sae"], flush=True)
    top_f = [int(f) for f in rank_units(a_tr, y[tr], np.where(alive)[0])[:16]]
    H = h_te.numpy()
    D_top = (H[y[te] == 1].mean(0) - H[y[te] == 0].mean(0))[:, top_f].T  # (16 features, n_tokens)
    pk = int(np.argmax(diff)); win = np.where(diff >= 0.5 * diff[pk])[0]  # token indices

    def top(r, k=5):
        o = np.argsort(-np.abs(r))[:k]; return [(ch[i], round(float(r[i]), 2)) for i in o]
    R["feature"] = dict(index=f_star, favours=favours,
                        selection="training subjects only: largest |AUC-0.5|, ties broken by |Cohen's d| "
                                  "(the model separates its own training trials almost perfectly, so AUC ties are common)",
                        n_features_tied_at_max_train_auc=int(np.sum(np.round(np.abs(auc_tr - 0.5), 6) == np.round(np.abs(auc_tr - 0.5).max(), 6))), auc_train=P1["auc_train"],
                        auc_heldout=P1["auc_te"], auc_heldout_favoured=P1["auc_heldout_favoured"],
                        auc_note="auc_* use right as positive class; *_favoured is oriented to the favoured class",
                        peak_time_s=float(tt[pk]), window_s=[float(tt[win[0]]), float(tt[win[-1]])],
                        rho_mu_top=top(rho["mu"]), rho_beta_top=top(rho["beta"]),
                        rho_mu_C3=float(rho["mu"][ch.index("C3")]), rho_mu_C4=float(rho["mu"][ch.index("C4")]),
                        rho_beta_C3=float(rho["beta"][ch.index("C3")]), rho_beta_C4=float(rho["beta"][ch.index("C4")]),
                        location_8_30Hz=P1["loc"]["mu_beta"])
    print(R["feature"], flush=True)

    # ---------------- 5. activation patching right -> left on held-out subjects
    logits_te = predict(model, Xn(te)); pred_te = logits_te.argmax(1).numpy()
    R_ok = np.where((y[te] == 1) & (pred_te == 1))[0]; L_ok = np.where((y[te] == 0) & (pred_te == 0))[0]
    rng = np.random.default_rng(args.seed); P = min(50, len(R_ok), len(L_ok) - 1)
    if P < 1:
        raise RuntimeError(f"Fold-1 model has {len(R_ok)} correct right / {len(L_ok)} correct left held-out "
                           "trials; need >=1 and >=2 for patching. Train longer (--epochs) or add subjects.")
    ci, ki = rng.choice(R_ok, P, replace=False), rng.choice(L_ok, P, replace=False)
    di = np.array([rng.choice(L_ok[L_ok != k]) for k in ki])  # same-class donor (control)
    T = lambda idx, src=None: torch.tensor(Xn(te, 0, src)[idx], dtype=torch.float32)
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
    print(R["patching"], flush=True)

    # ---------------- 6. SAE feature ablation vs matched controls
    cls = 1 if favours == "right" else 0
    sign = 1 if cls == 1 else -1  # positive effect = pushes toward the other class

    def ablation(src, pred_src):
        idx_ok = np.where((y[te] == cls) & (pred_src == cls))[0]
        xa = T(idx_ok, src)
        ld0, ld1 = ablate_sae_feature(model, sae, xa, L, f_star)
        eff = float(np.mean(sign * (ld0 - ld1))); flip = float(np.mean(np.sign(ld1) != np.sign(ld0)))
        mean_act = a_tr.mean(0)
        cands = [f for f in np.argsort(np.abs(mean_act - mean_act[f_star])) if f != f_star and alive[f]][:20]
        e_c, f_c = [], []
        for f in cands:
            c0, c1 = ablate_sae_feature(model, sae, xa, L, int(f))
            e_c.append(np.mean(sign * (c0 - c1))); f_c.append(np.mean(np.sign(c1) != np.sign(c0)))
        return dict(n_trials=int(len(idx_ok)), feature=f_star,
                    target_logit_diff_baseline_mean=float(np.mean(sign * ld0)),
                    drop_feature=eff, drop_controls_mean=float(np.mean(e_c)),
                    drop_controls_sd=float(np.std(e_c)), flip_rate_feature=flip,
                    flip_rate_controls_mean=float(np.mean(f_c)),
                    n_controls=len(cands), control_rule="20 alive features closest in mean activation"), e_c
    R["ablation"], eff_ctrl = ablation(None, pred_te)
    eff_star = R["ablation"]["drop_feature"]
    print(R["ablation"], flush=True)

    # ---------------- 7. superposition check (fold 1, held-out subjects)
    Z_res_tr, Z_res_te = Rtr.mean(1).numpy(), Rte.mean(1).numpy()          # 64 residual-stream dimensions
    Z_sae_tr, Z_sae_te = a_tr, P1["a_te"]                                   # 256 SAE features
    pca = PCA(n_components=args.d_model, random_state=0).fit(Z_res_tr)
    Z_pca_tr, Z_pca_te = pca.transform(Z_res_tr), pca.transform(Z_res_te)
    sel_res = np.array([abs(safe_auc(y[te], Z_res_te[:, d]) - 0.5) for d in range(Z_res_te.shape[1])])
    sel_sae = np.array([abs(safe_auc(y[te], Z_sae_te[:, f]) - 0.5) for f in np.where(alive)[0]])
    ks = [1, 2, 4, 8, 16, 32, 64]
    curve = dict(residual=kbest_curve(Z_res_tr, y[tr], Z_res_te, y[te], ks),
                 pca=kbest_curve(Z_pca_tr, y[tr], Z_pca_te, y[te], ks),
                 sae=kbest_curve(Z_sae_tr, y[tr], Z_sae_te, y[te], ks, units=np.where(alive)[0]))
    Wd = sae.W_dec.detach().numpy(); Wd = Wd / np.linalg.norm(Wd, axis=1, keepdims=True)
    Wa = Wd[alive]; cos = np.abs(Wa @ Wa.T)[np.triu_indices(len(Wa), 1)]
    energy = (h_tr.numpy() ** 2).mean((0, 1))[alive]                     # E[h_f^2]
    c = energy[:, None] * Wa ** 2                                          # contribution of feature f to dimension d
    pr_dim = c.sum(0) ** 2 / (c ** 2).sum(0)                               # effective number of features per dimension
    R["superposition"] = dict(
        layer=R["sae"]["layer"], n_dims=int(args.d_model), n_alive_features=int(alive.sum()),
        selectivity="|held-out AUC - 0.5| of each unit's trial-mean activation (left vs right)",
        residual_dims_selectivity_median=float(np.median(sel_res)), residual_dims_selectivity_max=float(sel_res.max()),
        sae_features_selectivity_median=float(np.median(sel_sae)), sae_features_selectivity_max=float(sel_sae.max()),
        kbest_ks=ks, kbest_balanced_acc=curve,
        kbest_note="logistic regression on the k most selective units (chosen on training subjects), held-out subjects",
        decoder_mean_abs_cos=float(cos.mean()), random_mean_abs_cos=float(np.sqrt(2 / (np.pi * args.d_model))),
        features_per_dim_median=float(np.median(pr_dim)),
        features_per_dim_note="participation ratio of SAE-feature contributions (E[h^2] x decoder weight^2) to each dimension",
        caveat="Consistent with features stored in superposition; does not prove it.")
    print(R["superposition"], flush=True)

    # ---------------- 8. feature consistency across folds (+ 9. artifact control)
    bp_cln = ({b: band_logpower(Xc, sfreq, lo, hi) for b, (lo, hi) in bands.items()} if Xc is not None else None)
    per_fold, topo_raw, topo_cln, diffs = [], [], [], []
    for k, F in enumerate(folds):
        m_k, tr_k, te_k = F["model"], F["tr"], F["te"]
        sae_k = sae if k == 0 else train_sae(m_k, Xn(tr_k, k), L, args.l1, args.d_model, args.seed)
        with torch.no_grad():
            ht = sae_k.encode(residual(m_k, Xn(tr_k, k), L)).numpy()
            he = sae_k.encode(residual(m_k, Xn(te_k, k), L)).numpy()
        Pk = feature_profile(ht, y[tr_k], he, y[te_k], {b: v[te_k] for b, v in bp_raw.items()}, ch)
        row = dict(fold=k + 1, feature=Pk["f"], favours=Pk["favours"], auc_train=Pk["auc_train"],
                   auc_heldout_favoured=Pk["auc_heldout_favoured"],
                   window_s=[float(tt[i]) for i in np.where(Pk["diff"] >= 0.5 * Pk["diff"].max())[0][[0, -1]]],
                   location_raw=Pk["loc"]["mu_beta"])
        topo_raw.append(Pk["rho"]["mu_beta"]); diffs.append(Pk["diff"])
        if Xc is not None:
            Xte_c = Xn(te_k, k, XAc)
            with torch.no_grad():
                hc = sae_k.encode(residual(m_k, Xte_c, L)).numpy()
            Pc = feature_profile(ht, y[tr_k], hc, y[te_k], {b: v[te_k] for b, v in bp_cln.items()}, ch, f=Pk["f"])
            row.update(auc_heldout_favoured_ica=Pc["auc_heldout_favoured"], location_ica=Pc["loc"]["mu_beta"],
                       decoder_bacc_raw=float(acc_tf[k]),
                       decoder_bacc_ica=float(balanced_accuracy_score(y[te_k], predict(m_k, Xte_c).argmax(1).numpy())))
            topo_cln.append(Pc["rho"]["mu_beta"])
        per_fold.append(row); print(row, flush=True)
    pairs = [(i, j) for i in range(len(folds)) for j in range(i + 1, len(folds))]
    R["feature_consistency"] = dict(
        rule="same selection rule on each fold: most class-selective SAE feature on training subjects (|AUC-0.5|, ties by |Cohen d|)",
        folds=per_fold,
        n_folds_favour_left=int(sum(r["favours"] == "left" for r in per_fold)),
        n_folds_top_electrode_edge=int(sum(r["location_raw"]["top_is_edge"] for r in per_fold)),
        n_folds_edge_gt_central=int(sum(r["location_raw"]["edge_mean_abs_rho"] > r["location_raw"]["central_mean_abs_rho"]
                                        for r in per_fold)),
        topography_similarity_mean=float(np.mean([spearmanr(topo_raw[i], topo_raw[j])[0] for i, j in pairs])),
        timecourse_similarity_mean=float(np.mean([pearsonr(diffs[i], diffs[j])[0] for i, j in pairs])),
        similarity_note="mean pairwise Spearman (8-30 Hz correlation maps) / Pearson (favoured-minus-other time course) across folds",
        central_electrodes=CENTRAL, edge_electrodes=EDGE)
    print({k: v for k, v in R["feature_consistency"].items() if k != "folds"}, flush=True)
    if Xc is not None:
        logits_c = predict(model, Xn(te, 0, XAc)).argmax(1).numpy()
        abl_c, _ = ablation(XAc, logits_c)
        nrem = [v["n_removed"] for v in ica_log.values()]
        R["artifact_control"] = dict(
            method="per-subject ICA (FastICA, 20 components, fit on 1-45 Hz); removed components correlated with "
                   "Fp1/Fp2 (eye proxy, MNE find_bads_eog z>3) or muscle-like (MNE find_bads_muscle, threshold 0.8 instead "
                   "of the default 0.5, which flagged up to 17/20 components); same epochs, "
                   "same models and SAEs, EA matrices of the uncleaned data",
            n_components_removed_mean=float(np.mean(nrem)), n_components_removed_per_subject={int(k): v for k, v in ica_log.items()}, n_components_removed_range=[int(min(nrem)), int(max(nrem))],
            feature_auc_raw=[r["auc_heldout_favoured"] for r in per_fold],
            feature_auc_ica=[r["auc_heldout_favoured_ica"] for r in per_fold],
            decoder_bacc_raw=[r["decoder_bacc_raw"] for r in per_fold],
            decoder_bacc_ica=[r["decoder_bacc_ica"] for r in per_fold],
            fold1_ablation_ica=abl_c,
            caveat="Models were trained on uncleaned data; this tests whether the selected features depend on "
                   "eye/muscle-like components, not how a model trained on cleaned data would behave.")
        print(R["artifact_control"], flush=True)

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
    ax.set_title(f"Held-out AUC ({favours}) = {P1['auc_heldout_favoured']:.2f}", fontsize=11)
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
    ax.set_xlabel("Drop in target logit difference"); ax.set_ylabel("# features")
    ax.legend(frameon=False, fontsize=9, loc="center", bbox_to_anchor=(0.6, 0.62))
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_ablation.png", dpi=300); plt.close()

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for a2, (name, Pp) in zip(axs, [("CSP+LDA", pred_csp_all), ("Transformer", pred_tf_all)]):
        C = confusion_matrix(y, Pp, normalize="true")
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

    # superposition: selectivity per unit + k-best decoding curve
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    bins = np.linspace(0, max(sel_res.max(), sel_sae.max()) * 1.05, 20)
    axs[0].hist(sel_res, bins=bins, density=True, alpha=.6, color="#9aa5b1", label=f"residual dimensions (n={len(sel_res)})")
    axs[0].hist(sel_sae, bins=bins, density=True, alpha=.6, color="#2f6db5", label=f"SAE features (n={len(sel_sae)})")
    axs[0].set_xlabel("Class selectivity |AUC − 0.5| (held-out)"); axs[0].set_ylabel("density"); axs[0].legend(frameon=False, fontsize=9)
    for key, lab, col in [("sae", "SAE features", "#2f6db5"), ("residual", "residual dimensions", "#7f8c8d"),
                          ("pca", "PCA components", "#e67e22")]:
        axs[1].plot(ks, curve[key], marker="o", color=col, label=lab)
    axs[1].axhline(acc_tf[0], ls="--", color="k", lw=1); axs[1].text(ks[-1], acc_tf[0] + .005, "full model", ha="right", fontsize=9)
    axs[1].axhline(0.5, ls=":", color="#c0392b", lw=1)
    axs[1].set_xscale("log", base=2); axs[1].set_xticks(ks, [str(k) for k in ks])
    axs[1].set_xlabel("k most selective units (chosen on training subjects)"); axs[1].set_ylabel("Held-out balanced accuracy")
    axs[1].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_superposition.png", dpi=300); plt.close()

    # consistency across folds (+ ICA re-test)
    rows = 2 if topo_cln else 1
    fig, axs = plt.subplots(rows, len(folds), figsize=(2.3 * len(folds), 2.5 * rows + .4), squeeze=False)
    vl = max(np.nanmax(np.abs(t)) for t in topo_raw + topo_cln)
    for k, r in enumerate(per_fold):
        im, _ = mne.viz.plot_topomap(topo_raw[k], info, axes=axs[0, k], show=False, cmap="RdBu_r", vlim=(-vl, vl))
        axs[0, k].set_title(f"Fold {k+1}: f{r['feature']} ({r['favours']})\nAUC {r['auc_heldout_favoured']:.2f}", fontsize=9)
        if topo_cln:
            mne.viz.plot_topomap(topo_cln[k], info, axes=axs[1, k], show=False, cmap="RdBu_r", vlim=(-vl, vl))
            axs[1, k].set_title(f"after ICA: AUC {r['auc_heldout_favoured_ica']:.2f}", fontsize=9)
    axs[0, 0].text(-0.35, 0.5, "uncleaned", transform=axs[0, 0].transAxes, rotation=90, va="center", fontsize=10)
    if topo_cln:
        axs[1, 0].text(-0.35, 0.5, "ICA-cleaned", transform=axs[1, 0].transAxes, rotation=90, va="center", fontsize=10)
    fig.colorbar(im, ax=axs, shrink=.6, label="ρ with 8–30 Hz power")
    fig.savefig(f"{args.out}/fig_feature_consistency.png", dpi=300, bbox_inches="tight"); plt.close()

    np.savez(f"{args.out}/arrays.npz", times_tokens=tt, feature_tc_left=m_l, feature_tc_right=m_r,
             rho_mu=rho["mu"], rho_beta=rho["beta"], ch_names=np.array(ch), patch_real=med_real, patch_ctrl=med_ctrl,
             patch_edges_s=np.array(wt), ablation_controls=np.array(eff_ctrl), ablation_feature=eff_star,
             top_features=np.array(top_f), top_feature_diff=D_top, auc_train=auc_tr,
             acc_tf=np.array(acc_tf), acc_csp=np.array(acc_csp), y=y, pred_tf=pred_tf_all, pred_csp=pred_csp_all,
             sel_res=sel_res, sel_sae=sel_sae, topo_raw=np.array(topo_raw),
             topo_ica=np.array(topo_cln) if topo_cln else np.zeros(0), fold_diffs=np.array(diffs))

    with open(f"{args.out}/results.json", "w") as fh:
        json.dump(R, fh, indent=2)
    print(f"\nSaved {args.out}/results.json, arrays.npz and 8 figures.")


if __name__ == "__main__":
    main()
