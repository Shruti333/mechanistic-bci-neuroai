"""PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB) loading and alignment."""
import mne


def load_eegbci_imagery(subjects, runs=(4, 8, 12), tmin=0.5, tmax=2.5, l_freq=8.0, h_freq=30.0,
                        sfreq=160.0, verbose=False, with_rest=False):
    """Left (T1) vs right (T2) fist motor imagery from PhysioNet EEGMMIDB.

    Downloads the runs via MNE on first use (cached under ~/mne_data).

    Returns
        X      : float32 array (n_trials, n_channels, n_times)
        y      : int64 array, 0 = left fist, 1 = right fist
        groups : int array, subject id per trial (for leave-subjects-out CV)
        info   : mne.Info with a standard_1005 montage (for topomaps)
        times  : array of epoch sample times in seconds relative to cue
        onset_s: (only if with_rest) cue onset in seconds from the start of that subject's recording

    with_rest=True also returns rest (T0) periods as class 2, cut with the same window; trials stay
    in chronological order within each subject.
    """
    import numpy as np
    from mne.datasets import eegbci

    Xs, ys, gs, ons, info, times = [], [], [], [], None, None
    ann_ids, ev_ids = dict(T1=1, T2=2), dict(left=1, right=2)
    if with_rest:
        ann_ids["T0"], ev_ids["rest"] = 3, 3
    for s in subjects:
        files = eegbci.load_data(s, list(runs), update_path=True, verbose=verbose)
        raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True, verbose=verbose) for f in files])
        eegbci.standardize(raw)
        try:  # MNE >= 1.13 renamed standard_1005 -> colin27_1005
            mon = mne.channels.make_standard_montage("colin27_1005")
        except ValueError:
            mon = mne.channels.make_standard_montage("standard_1005")
        raw.set_montage(mon, verbose=verbose)
        if raw.info["sfreq"] != sfreq:  # a few subjects were recorded at 128 Hz
            raw.resample(sfreq, verbose=verbose)
        raw.filter(l_freq, h_freq, fir_design="firwin", verbose=verbose)
        events, _ = mne.events_from_annotations(raw, event_id=ann_ids, verbose=verbose)
        ep = mne.Epochs(raw, events, event_id=ev_ids, tmin=tmin, tmax=tmax,
                        baseline=None, picks="eeg", preload=True, verbose=verbose)
        Xs.append(ep.get_data(copy=False).astype(np.float32))
        ys.append(ep.events[:, 2] - 1)
        gs.append(np.full(len(ep), s))
        ons.append((ep.events[:, 0] - raw.first_samp) / raw.info["sfreq"])
        if info is None:
            info, times = ep.info, ep.times
        print(f"subject {s}: {len(ep)} trials")
    out = (np.concatenate(Xs), np.concatenate(ys).astype(np.int64), np.concatenate(gs), info, times)
    return out + (np.concatenate(ons),) if with_rest else out


def euclidean_align(X, groups, ref_mask=None):
    """Euclidean alignment (He & Wu, 2019): whiten each subject's trials by the inverse square root
    of that subject's mean spatial covariance. Uses no labels, so it can be applied to held-out
    subjects from their own unlabelled trials. Note: aligned channels are mixtures of electrodes,
    so electrode-level analyses (topomaps) must use the unaligned data.
    ref_mask: optional boolean mask of trials used to estimate each subject's covariance (default all).
    """
    import numpy as np
    Xa = np.empty_like(X)
    for s in np.unique(groups):
        m = groups == s
        r = m if ref_mask is None else m & ref_mask
        C = np.einsum("nct,ndt->cd", X[r].astype(np.float64), X[r].astype(np.float64)) / (r.sum() * X.shape[-1])
        w, V = np.linalg.eigh(C)
        W = (V / np.sqrt(np.clip(w, w.max() * 1e-10, None))) @ V.T
        Xa[m] = np.einsum("cd,ndt->nct", W, X[m]).astype(X.dtype)
    return Xa
