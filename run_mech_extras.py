"""Additional mechanistic checks on the fold-1 model (adds to run_analysis.py; changes none of its numbers).

  python run_mech_extras.py      # needs results/models/fold1.pt and results/results.json

A. Ablation variants for the selected layer-2 SAE feature: zero (as in results.json), mean (training-set
   mean per token) and resample (values from random training trials), each vs the same 20 matched controls.
   Zero ablation can push activations off-distribution; mean/resample ablation keep them in range.
B. SAE fidelity: held-out accuracy / cross-entropy when the model runs on the SAE reconstruction instead of
   its own layer-2 residual stream ("loss recovered", relative to mean-ablating the whole residual stream).
C. Where the decision forms: logit lens (the readout applied to each residual-stream layer) and per-component
   activation patching (each attention head and each MLP, right -> left, with a same-class control),
   plus mean-ablation of each component. The layers are post-LayerNorm, so direct logit attribution
   does not decompose linearly; patching/ablation are used instead.
D. Feature dashboard: activation distributions, per-held-out-subject AUC, most-activating trials and the
   EEG power spectrum of high- vs low-activation trials.

Model mechanisms only: none of this says anything about brain circuits.
Writes results/mech_extras.json, fig_ablation_variants.png, fig_components.png, fig_feature_dashboard.png.
"""
import argparse, json
import numpy as np
import torch
import torch.nn.functional as Fn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from run_analysis import subject_list, residual, train_sae, feature_profile, safe_auc, predict, band_logpower
from src.data_loader_physio import load_eegbci_imagery, euclidean_align, CENTRAL, EDGE
from src.model import EEGTransformer
from src.interpretability import logit_diff


# ---------------------------------------------------------------- manual layer forward (per-component access)
def layer_forward(blk, x, z_override=None, mlp_override=None):
    """Post-LN nn.TransformerEncoderLayer forward in eval mode, exposing per-head outputs.

    z_override(z) -> z, with z: (B, H, T, d_head) head outputs before the output projection.
    mlp_override(m) -> m, with m: (B, T, d) MLP output. Returns (out, z, m)."""
    sa = blk.self_attn; H = sa.num_heads; B, T, D = x.shape; dh = D // H
    qkv = Fn.linear(x, sa.in_proj_weight, sa.in_proj_bias)
    q, k, v = [t.view(B, T, H, dh).transpose(1, 2) for t in qkv.chunk(3, dim=-1)]
    att = torch.softmax(q @ k.transpose(-1, -2) / dh ** 0.5, dim=-1)
    z = att @ v
    if z_override is not None:
        z = z_override(z)
    a = sa.out_proj(z.transpose(1, 2).reshape(B, T, D))
    x1 = blk.norm1(x + a)
    m = blk.linear2(blk.activation(blk.linear1(x1)))
    if mlp_override is not None:
        m = mlp_override(m)
    return blk.norm2(x1 + m), z, m


@torch.no_grad()
def run_with(model, x, layer=None, z_override=None, mlp_override=None):
    h = model.embed(x)
    for i, blk in enumerate(model.transformer_encoder.layers):
        h, _, _ = layer_forward(blk, h, *(z_override, mlp_override) if i == layer else (None, None))
    return model.classifier(h.mean(1))


@torch.no_grad()
def components(model, x):
    """Per-layer head outputs z (B,H,T,dh) and MLP outputs m (B,T,d) of the unmodified forward pass."""
    h = model.embed(x); Z, M = [], []
    for blk in model.transformer_encoder.layers:
        h, z, m = layer_forward(blk, h); Z.append(z); M.append(m)
    return Z, M


@torch.no_grad()
def replace_feature(model, sae, x, layer, f, new):
    """Replace SAE feature f at `layer` by `new` (B, T), keeping the SAE error term."""
    r = model(x, return_resid=True)[1][layer]
    h = sae.encode(r); err = r - sae.decode(h); h = h.clone(); h[..., f] = new
    return logit_diff(model.run_from(sae.decode(h) + err, layer)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    R = json.load(open(f"{args.out}/results.json")); cfg = R["config"]
    ck = torch.load(f"{args.out}/models/fold1.pt", weights_only=False)
    subjects = subject_list(cfg["subjects"], cfg["exclude"])
    X, y, groups, info, times = load_eegbci_imagery(subjects)
    sfreq, ch = info["sfreq"], info["ch_names"]
    XA = euclidean_align(X, groups) if cfg["align"] == "ea" else X
    tr, te = next(iter(GroupKFold(n_splits=cfg["folds"]).split(X, y, groups)))
    assert np.unique(groups[te]).tolist() == ck["te_subjects"], "fold-1 split does not match the saved model"
    T_ = lambda idx: torch.tensor((XA[idx] - ck["mu"]) / np.float32(ck["sd"]), dtype=torch.float32)  # float32 as in run_analysis
    model = EEGTransformer(X.shape[1], X.shape[2], n_classes=2, d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                           dropout=0.3, frontend=cfg["frontend"])
    model.load_state_dict(ck["state"]); model.eval()
    L = cfg["n_layers"]; tt = model.token_times(times); rng = np.random.default_rng(cfg["seed"])
    Xtr, Xte = T_(tr), T_(te)
    with torch.no_grad():  # the manual forward must reproduce the model exactly
        assert torch.allclose(run_with(model, Xte[:64]), model(Xte[:64]), atol=1e-4), "manual forward mismatch"

    # same SAE as run_analysis (same data, settings and seed -> same weights); check it picks the same feature
    sae = train_sae(model, Xtr.numpy(), L, cfg["l1"], cfg["d_model"], cfg["seed"])
    with torch.no_grad():
        Rtr, Rte = residual(model, Xtr.numpy(), L), residual(model, Xte.numpy(), L)
        h_tr, h_te = sae.encode(Rtr), sae.encode(Rte)
    bp = {b: band_logpower(X[te], sfreq, lo, hi) for b, (lo, hi) in dict(mu_beta=(8, 30)).items()}
    P = feature_profile(h_tr.numpy(), y[tr], h_te.numpy(), y[te], bp, ch)
    f = P["f"]; assert f == R["feature"]["index"], f"retrained SAE picked feature {f}, results.json has {R['feature']['index']}"
    alive = P["alive"]; E = {"feature": f, "model": "fold-1 transformer, held-out subjects", "layer": L}

    # ---------------- A. ablation variants
    cls = 1 if P["favours"] == "right" else 0; sign = 1 if cls == 1 else -1
    logits = predict(model, Xte.numpy()); pred = logits.argmax(1).numpy()
    idx = np.where((y[te] == cls) & (pred == cls))[0]; xa = Xte[idx]
    ld0 = logit_diff(model(xa)).detach().numpy()
    mean_act = h_tr.mean(1).numpy().mean(0)
    cands = [int(k) for k in np.argsort(np.abs(mean_act - mean_act[f])) if k != f and alive[k]][:20]
    pick = rng.integers(0, len(tr), len(idx))           # one random training trial per ablated trial
    def variants(k):
        new = {"zero": torch.zeros(len(idx), len(tt)),
               "mean": h_tr[:, :, k].mean(0, keepdim=True).expand(len(idx), -1),
               "resample": h_tr[pick, :, k]}
        return {v: float(np.mean(sign * (ld0 - replace_feature(model, sae, xa, L, k, n)))) for v, n in new.items()}
    eff_f = variants(f); eff_c = [variants(k) for k in cands]
    E["ablation_variants"] = {v: dict(drop_feature=eff_f[v], drop_controls_mean=float(np.mean([c[v] for c in eff_c])),
                                      drop_controls_sd=float(np.std([c[v] for c in eff_c])),
                                      z_vs_controls=float((eff_f[v] - np.mean([c[v] for c in eff_c])) / (np.std([c[v] for c in eff_c]) + 1e-12)))
                              for v in eff_f}
    E["ablation_variants"]["n_trials"] = int(len(idx)); E["ablation_variants"]["baseline_logit_diff_mean"] = float(np.mean(sign * ld0))
    print("A", json.dumps(E["ablation_variants"], indent=1), flush=True)

    # ---------------- B. SAE fidelity (accuracy / CE recovered)
    yt = torch.tensor(y[te])
    with torch.no_grad():
        lo_sae = model.classifier(sae.decode(h_te).mean(1))      # layer L is the last layer: readout directly
        lo_mean = model.classifier(Rtr.mean(0, keepdim=True).expand_as(Rte).mean(1))
    ce = lambda lo: float(Fn.cross_entropy(lo, yt))
    bacc = lambda lo: float(balanced_accuracy_score(y[te], lo.argmax(1).numpy()))
    E["sae_fidelity"] = dict(bacc_clean=bacc(logits), bacc_sae=bacc(lo_sae), bacc_mean_ablated=bacc(lo_mean),
                             ce_clean=ce(logits), ce_sae=ce(lo_sae), ce_mean_ablated=ce(lo_mean),
                             ce_recovered=(ce(lo_mean) - ce(lo_sae)) / (ce(lo_mean) - ce(logits)),
                             prediction_agreement=float((lo_sae.argmax(1) == logits.argmax(1)).float().mean()),
                             note="model run on the SAE reconstruction of the layer-2 residual stream (no error term)")
    print("B", E["sae_fidelity"], flush=True)

    # ---------------- C. logit lens + per-component patching / ablation
    with torch.no_grad():
        res_te = model(Xte, return_resid=True)[1]
    E["logit_lens"] = {f"resid_{i}": bacc(model.classifier(r.mean(1))) for i, r in enumerate(res_te)}
    E["logit_lens_note"] = "readout applied to the mean-pooled residual stream after each layer (resid_0 = embedding)"
    R_ok = np.where((y[te] == 1) & (pred == 1))[0]; L_ok = np.where((y[te] == 0) & (pred == 0))[0]
    P_ = min(50, len(R_ok), len(L_ok) - 1)
    ci, ki = rng.choice(R_ok, P_, replace=False), rng.choice(L_ok, P_, replace=False)
    di = np.array([rng.choice(L_ok[L_ok != k]) for k in ki])
    xc, xk, xd = Xte[ci], Xte[ki], Xte[di]
    with torch.no_grad():
        ld_c, ld_k = logit_diff(model(xc)), logit_diff(model(xk))
    den = ld_c - ld_k
    Zc, Mc = components(model, xc); Zd, Md = components(model, xd); Ztr, Mtr = components(model, Xtr)
    H = model.transformer_encoder.layers[0].self_attn.num_heads
    comp_names, rec, rec_ctrl, abl = [], [], [], []
    def recovery(lo):
        return float(np.median(((logit_diff(lo) - ld_k) / den).numpy()))
    for l in range(L):
        for hh in range(H):
            def zo(src):
                def f_(z, src=src, hh=hh):
                    z = z.clone(); z[:, hh] = src[:, hh]; return z
                return f_
            comp_names.append(f"L{l+1}.H{hh}")
            rec.append(recovery(run_with(model, xk, l, z_override=zo(Zc[l]))))
            rec_ctrl.append(recovery(run_with(model, xk, l, z_override=zo(Zd[l]))))
            zm = Ztr[l].mean(0, keepdim=True)
            abl.append(bacc(run_with(model, Xte, l, z_override=lambda z, zm=zm, hh=hh: torch.cat(
                [zm[:, i:i + 1].expand(z.shape[0], -1, -1, -1) if i == hh else z[:, i:i + 1] for i in range(H)], 1))))
        comp_names.append(f"L{l+1}.MLP")
        rec.append(recovery(run_with(model, xk, l, mlp_override=lambda m, s=Mc[l]: s)))
        rec_ctrl.append(recovery(run_with(model, xk, l, mlp_override=lambda m, s=Md[l]: s)))
        mm = Mtr[l].mean(0, keepdim=True)
        abl.append(bacc(run_with(model, Xte, l, mlp_override=lambda m, mm=mm: mm.expand_as(m))))
    E["components"] = dict(names=comp_names, patch_recovery_median=rec, patch_control_median=rec_ctrl,
                           mean_ablation_bacc=abl, bacc_clean=bacc(logits), n_pairs=int(P_),
                           note="patching: one component's output (all tokens) from a right trial into a left trial; "
                                "recovery 1 = full switch to the right trial's logit difference; control donor = another left trial. "
                                "Mean-ablation: component output replaced by its training-set mean; held-out balanced accuracy.")
    print("C", E["logit_lens"], list(zip(comp_names, np.round(rec, 3), np.round(rec_ctrl, 3), np.round(abl, 3))), flush=True)

    # ---------------- D. feature dashboard
    a_te = P["a_te"][:, f]; subj_te = groups[te]
    per_subj = {int(s): float(safe_auc(y[te][subj_te == s], a_te[subj_te == s]) if cls == 1 else
                              1 - safe_auc(y[te][subj_te == s], a_te[subj_te == s])) for s in np.unique(subj_te)}
    q_hi, q_lo = np.quantile(a_te, 0.8), np.quantile(a_te, 0.2)
    hi, lo_ = a_te >= q_hi, a_te <= q_lo
    fr = np.fft.rfftfreq(X.shape[-1], 1 / sfreq); band = (fr >= 6) & (fr <= 34)
    def spec(mask, chans):
        ci_ = [ch.index(c) for c in chans]
        Pw = np.abs(np.fft.rfft(X[te][mask][:, ci_], axis=-1)) ** 2
        return np.log(Pw.mean((0, 1)))[band]
    sp = {g: (spec(hi, chs) - spec(lo_, chs)).tolist() for g, chs in [("central", CENTRAL), ("edge", EDGE)]}
    top10 = np.argsort(-a_te)[:10]
    E["dashboard"] = dict(
        per_subject_auc_favoured=per_subj, n_subjects_auc_above_0_5=int(sum(v > 0.5 for v in per_subj.values())),
        n_subjects=len(per_subj), frac_trials_active=float((a_te > 0).mean()),
        top10_trials_class=[("right" if y[te][i] == 1 else "left") for i in top10],
        top10_trials_subject=[int(subj_te[i]) for i in top10],
        spectrum_hi_minus_lo_freqs=fr[band].tolist(), spectrum_hi_minus_lo=sp,
        spectrum_note="log power, top-20% minus bottom-20% activation trials (held-out), averaged over central or edge electrodes")
    print("D", {k: v for k, v in E["dashboard"].items() if "spectrum" not in k}, flush=True)
    json.dump(E, open(f"{args.out}/mech_extras.json", "w"), indent=2)

    # ---------------- figures
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6, 3.6))
    vs = ["zero", "mean", "resample"]
    for j, v in enumerate(vs):
        c = [cc[v] for cc in eff_c]
        ax.scatter(np.full(len(c), j) + np.linspace(-.15, .15, len(c)), c, color="#9aa5b1", s=14, label="matched controls" if j == 0 else None)
        ax.scatter([j], [eff_f[v]], color="#c0392b", s=70, marker="D", label=f"feature {f}" if j == 0 else None, zorder=3)
    ax.axhline(0, color="k", lw=.5); ax.set_xticks(range(3), ["zero\nablation", "mean\nablation", "resample\nablation"])
    ax.set_ylabel("Drop in target logit difference"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_ablation_variants.png", dpi=300); plt.close()

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(width_ratios=[.8, 1.6, 1.6]))
    ll = [E["logit_lens"][f"resid_{i}"] for i in range(L + 1)]
    axs[0].bar(range(L + 1), ll, color="#2f6db5"); axs[0].axhline(0.5, ls=":", color="#c0392b")
    axs[0].set_xticks(range(L + 1), ["embed"] + [f"layer {i}" for i in range(1, L + 1)]); axs[0].set_ylim(0.4, 0.75)
    axs[0].set_ylabel("Held-out bal. acc."); axs[0].set_title("Logit lens", fontsize=11)
    xx = np.arange(len(comp_names))
    axs[1].bar(xx - .2, rec, .4, color="#2f6db5", label="right → left"); axs[1].bar(xx + .2, rec_ctrl, .4, color="#9aa5b1", label="control: left → left")
    axs[1].set_xticks(xx, comp_names, rotation=45, fontsize=9); axs[1].set_ylabel("Median recovery"); axs[1].legend(frameon=False, fontsize=8)
    axs[1].set_title("Patching one component", fontsize=11)
    axs[2].bar(xx, np.array(abl) - bacc(logits), color="#e67e22"); axs[2].axhline(0, color="k", lw=.5)
    axs[2].set_xticks(xx, comp_names, rotation=45, fontsize=9); axs[2].set_ylabel("Δ balanced accuracy")
    axs[2].set_title("Mean-ablating one component", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_components.png", dpi=300); plt.close()

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
    bins = np.linspace(0, np.quantile(a_te, .99), 30)
    axs[0].hist(a_te[y[te] == 0], bins=bins, alpha=.6, color="#e67e22", label="left"); axs[0].hist(a_te[y[te] == 1], bins=bins, alpha=.6, color="#2f6db5", label="right")
    axs[0].set_xlabel(f"Feature {f} mean activation"); axs[0].set_ylabel("# held-out trials"); axs[0].legend(frameon=False)
    sv = np.array(sorted(per_subj.values()))
    axs[1].scatter(range(len(sv)), sv, color="#2f6db5", s=18); axs[1].axhline(0.5, ls=":", color="#c0392b")
    axs[1].set_xlabel("Held-out subject (sorted)"); axs[1].set_ylabel(f"AUC ({P['favours']})")
    axs[1].set_title(f"{E['dashboard']['n_subjects_auc_above_0_5']}/{len(sv)} subjects above 0.5", fontsize=11)
    for g, col in [("central", "#2f6db5"), ("edge", "#c0392b")]:
        axs[2].plot(fr[band], sp[g], color=col, label=f"{g} electrodes")
    axs[2].axhline(0, color="k", lw=.5); axs[2].set_xlabel("Frequency (Hz)"); axs[2].set_ylabel("Δ log power (high − low)")
    axs[2].legend(frameon=False, fontsize=9); axs[2].set_title("EEG of high- vs low-activation trials", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{args.out}/fig_feature_dashboard.png", dpi=300); plt.close()
    print(f"Saved {args.out}/mech_extras.json, fig_ablation_variants.png, fig_components.png, fig_feature_dashboard.png")


if __name__ == "__main__":
    main()
