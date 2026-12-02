"""PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB) loading and alignment."""
import mne
import numpy as np

# Subjects commonly excluded in EEGMMIDB studies because of recording irregularities
# (different sampling rate / trial timing or annotation problems). Pre-specified, not result-driven.
EXCLUDED_SUBJECTS = (88, 89, 92, 100, 104)

CENTRAL = ["FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
           "CP3", "CP1", "CPz", "CP2", "CP4"]                    # sensorimotor sites (mu/beta ERD)
EDGE = ["Fp1", "Fpz", "Fp2", "AF7", "AF8", "F7", "F8", "FT7", "FT8",
        "T7", "T8", "T9", "T10", "TP7", "TP8"]                    # sites prone to eye / muscle activity


def _read_raw(s, runs, sfreq, verbose):
    from mne.datasets import eegbci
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
    return raw


def ica_clean(raw, n_components=20, seed=0, muscle_threshold=0.8, verbose=False):
    """Remove eye- and muscle-like ICA components (no EOG channels in EEGMMIDB, so Fp1/Fp2 act as
    EOG proxies; muscle components by MNE's find_bads_muscle, which multiplies three criteria - spectral
    slope, peripheral focus, low spatial smoothness - and compares the product with threshold**3).
    MNE's default threshold 0.5 (product > 0.125) flagged up to 17 of 20 components here, so a stricter,
    pre-specified 0.8 (product > 0.51) is used. Returns (cleaned raw, info dict)."""
    from mne.preprocessing import ICA
    r = raw.copy().filter(1.0, 45.0, fir_design="firwin", verbose=verbose)
    ica = ICA(n_components=n_components, method="fastica", random_state=seed, max_iter="auto", verbose=verbose)
    ica.fit(r, verbose=verbose)
    eog, _ = ica.find_bads_eog(r, ch_name=["Fp1", "Fp2"], verbose=verbose)
    try:
        mus, _ = ica.find_bads_muscle(r, threshold=muscle_threshold, verbose=verbose)
    except Exception:
        mus = []
    ica.exclude = sorted(set(int(i) for i in list(eog) + list(mus)))
    return ica.apply(raw.copy(), verbose=verbose), dict(eog=[int(i) for i in eog], muscle=[int(i) for i in mus],
                                                       n_removed=len(ica.exclude))


def load_eegbci_imagery(subjects, runs=(4, 8, 12), tmin=0.5, tmax=2.5, l_freq=8.0, h_freq=30.0,
                        sfreq=160.0, verbose=False, with_rest=False, clean=None, ica_log=None):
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
    clean="ica": remove eye/muscle ICA components before band-pass (artifact control); per-subject
    component counts are written into the dict `ica_log` if given.
    """
    Xs, ys, gs, ons, info, times = [], [], [], [], None, None
    ann_ids, ev_ids = dict(T1=1, T2=2), dict(left=1, right=2)
    if with_rest:
        ann_ids["T0"], ev_ids["rest"] = 3, 3
    for s in subjects:
        raw = _read_raw(s, runs, sfreq, verbose)
        if clean == "ica":
            raw, log = ica_clean(raw, seed=int(s), verbose=verbose)
            if ica_log is not None:
                ica_log[int(s)] = log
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
        print(f"subject {s}: {len(ep)} trials" + (f", ICA removed {ica_log[int(s)]['n_removed']}"
                                                  if clean == "ica" and ica_log is not None else ""), flush=True)
    out = (np.concatenate(Xs), np.concatenate(ys).astype(np.int64), np.concatenate(gs), info, times)
    return out + (np.concatenate(ons),) if with_rest else out


def load_eegbci_continuous(subject, runs=(4, 8, 12), sfreq=160.0, verbose=False):
    """Continuous (unfiltered) recording of one subject's imagery runs, for simulated real-time replay.

    Returns
        data   : float64 array (n_channels, n_samples), volts, runs concatenated in time order
        sfreq  : sampling rate
        events : list of (onset_s, duration_s, label) with label 0 = left, 1 = right, 2 = rest
    """
    raw = _read_raw(subject, runs, sfreq, verbose)
    raw.pick("eeg")
    lab = {"T1": 0, "T2": 1, "T0": 2}
    events = [(float(a["onset"]) - raw.first_time, float(a["duration"]), lab[a["description"]])
              for a in raw.annotations if a["description"] in lab]
    return raw.get_data(), raw.info["sfreq"], events


def ea_matrices(X, groups, ref_mask=None, pinv=False):
    """Per-subject Euclidean-alignment matrices R^-1/2 (He & Wu, 2019). Uses no labels."""
    W = {}
    for s in np.unique(groups):
        m = groups == s
        r = m if ref_mask is None else m & ref_mask
        W[s] = ea_matrix(X[r], pinv=pinv)
    return W


def ea_matrix(Xs, pinv=False):
    """Inverse square root of the mean spatial covariance of trials Xs (n, C, T).

    pinv=True: pseudo-inverse square root for rank-deficient data (e.g. after ICA component removal):
    directions with eigenvalue < 1e-6 x max are set to 0 instead of being amplified."""
    Xs = Xs.astype(np.float64)
    C = np.einsum("nct,ndt->cd", Xs, Xs) / (len(Xs) * Xs.shape[-1])
    w, V = np.linalg.eigh(C)
    if pinv:
        keep = w > w.max() * 1e-6
        return (V[:, keep] / np.sqrt(w[keep])) @ V[:, keep].T
    return (V / np.sqrt(np.clip(w, w.max() * 1e-10, None))) @ V.T


def apply_ea(X, groups, W):
    Xa = np.empty_like(X)
    for s in np.unique(groups):
        m = groups == s
        Xa[m] = np.einsum("cd,ndt->nct", W[s], X[m]).astype(X.dtype)
    return Xa


def euclidean_align(X, groups, ref_mask=None):
    """Euclidean alignment (He & Wu, 2019): whiten each subject's trials by the inverse square root
    of that subject's mean spatial covariance. Uses no labels, so it can be applied to held-out
    subjects from their own unlabelled trials. Note: aligned channels are mixtures of electrodes,
    so electrode-level analyses (topomaps) must use the unaligned data.
    ref_mask: optional boolean mask of trials used to estimate each subject's covariance (default all).
    """
    return apply_ea(X, groups, ea_matrices(X, groups, ref_mask))
