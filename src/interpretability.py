"""Activation patching and SAE feature ablation for EEGTransformer."""
import torch


def logit_diff(logits):
    """Right-minus-left logit difference (class 1 - class 0)."""
    return logits[:, 1] - logits[:, 0]


@torch.no_grad()
def patch_residual_windows(model, x_clean, x_corrupt, x_ref=None, n_windows=8):
    """Patch clean residual activations into the corrupted run, one (layer, time window) at a time.

    x_ref: the trials whose logit difference defines "full recovery" (defaults to x_clean). Pass the
    real clean trials here when x_clean is a control donor, so both conditions share one scale.

    Returns
        recovery : array (n_layers + 1, n_windows, n_pairs); (ld_patched - ld_corrupt) / (ld_ref - ld_corrupt)
        edges    : list of n_windows + 1 token indices bounding the windows
    """
    import numpy as np
    model.eval()
    _, r_clean = model(x_clean, return_resid=True)
    lo_corrupt, r_corrupt = model(x_corrupt, return_resid=True)
    ld_ref = logit_diff(model(x_ref if x_ref is not None else x_clean))
    ld_corrupt = logit_diff(lo_corrupt)
    denom = ld_ref - ld_corrupt
    denom = torch.where(denom.abs() < 1e-6, torch.full_like(denom, 1e-6), denom)

    n_tok = r_corrupt[0].shape[1]  # residual-stream tokens (= samples for the raw front end)
    n_windows = min(n_windows, n_tok)
    edges = np.linspace(0, n_tok, n_windows + 1).astype(int).tolist()
    rec = np.zeros((len(r_corrupt), n_windows, len(x_corrupt)))
    for k in range(len(r_corrupt)):
        for w in range(n_windows):
            a, b = edges[w], edges[w + 1]
            h = r_corrupt[k].clone()
            h[:, a:b] = r_clean[k][:, a:b]
            ld = logit_diff(model.run_from(h, k))
            rec[k, w] = ((ld - ld_corrupt) / denom).numpy()
    return rec, edges


@torch.no_grad()
def ablate_sae_feature(model, sae, x, layer, feature):
    """Zero one SAE feature in the residual stream at `layer`, keeping the SAE reconstruction error.

    Returns (ld_original, ld_ablated) as numpy arrays of right-minus-left logit differences.
    """
    model.eval()
    logits, resid = model(x, return_resid=True)
    r = resid[layer]
    h = sae.encode(r)
    err = r - sae.decode(h)
    h_abl = h.clone()
    h_abl[..., feature] = 0
    ld1 = logit_diff(model.run_from(sae.decode(h_abl) + err, layer))
    return logit_diff(logits).numpy(), ld1.numpy()
