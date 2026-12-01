# Mechanistic interpretability of an EEG motor-imagery transformer

This project trains a small transformer to decode **left- vs right-fist motor imagery** from EEG. It then applies tools from language-model interpretability to see how the model reaches its decision: a **sparse autoencoder (SAE)**, **activation patching** and **feature ablation**, each compared against controls. Everything is evaluated on **subjects the model never saw during training**.

An offline extension then tests the closed-loop part of the original design on the same data: FES/orthosis commands, performance-drift forecasting and tDCS safety limits.

> **Model mechanisms are not brain mechanisms.** Patching and ablation show which *internal model activations* drive the model's output. They do not show that any brain circuit causes motor imagery. Where a model feature resembles a known EEG pattern, that is a correspondence, not evidence of a neural pathway.

---

## What was done and what is proposed

| | Status |
|---|---|
| Decoding on held-out subjects, with a CSP+LDA baseline | **Done** |
| SAE on the transformer's residual stream; one feature characterised | **Done** |
| Activation patching (layer × time) with a same-class control | **Done** |
| Feature ablation vs 20 matched control features | **Done** |
| FES/orthosis command layer: offline replay on held-out subjects, with confidence calibration and a rest gate | **Done (offline software only; no device or patient)** |
| Decoder-performance drift forecaster (LSTM) vs baselines | **Done (null result)** |
| tDCS safety limits: randomised stress test | **Done (software limits only)** |
| Closed-loop tDCS/FES on hardware or people; any efficacy claim | **Proposed**: needs a certified device and ethics approval |

---

## Data and evaluation

- **Dataset:** PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB v1.0.0; Schalk et al., 2004). Downloaded automatically through MNE.
- **Task:** runs 4, 8 and 12 (motor *imagery*), **T1 = left fist vs T2 = right fist**.
- **Subjects 1–20:** 900 trials (455 left, 445 right), 64 channels, 160 Hz.
- **Pre-processing:** 8–30 Hz band-pass. Window 0.5–2.5 s after the cue. Per-subject Euclidean alignment (He & Wu, 2019), which uses no labels.
- **Split:** 5-fold **leave-subjects-out** (GroupKFold). Test subjects never contribute to training, feature selection, temperature fitting or any other choice.
- **Metric:** balanced accuracy. Chance = 0.50.

## Model

- **Front end:** a temporal convolution (25 samples) and a spatial convolution (40 filters), then squaring, a 0.2 s average with a 0.1 s step, and a log. This gives **17 log band-power tokens** per trial, one every 0.1 s.
- **Transformer:** 2-layer encoder (d = 64, 4 heads), mean-pooled, with a linear readout.
- **SAE:** trained on the final residual stream (256 features, L1 = 1e-3). The settings were chosen by reconstruction quality and sparsity only, not by any downstream result.

---

## Results (subjects 1–20, held-out subjects)

### 1. Decoding

| Model | Balanced accuracy (mean ± SD over 5 folds) |
|---|---|
| CSP + LDA (baseline) | **0.633 ± 0.049** |
| Transformer | **0.607 ± 0.050** |
| Chance | 0.50 |

The transformer is above chance and comparable to, slightly below, the CSP+LDA baseline.

Folds — transformer 0.588 / 0.628 / 0.561 / 0.694 / 0.562; CSP+LDA 0.638 / 0.633 / 0.556 / 0.711 / 0.628.

### 2. SAE feature (fold 1)

- **SAE quality on held-out subjects:** 0.90 of the variance reconstructed, 28 active features per token on average.
- **Feature selection:** feature **#80** was selected on *training* subjects as the most class-selective. It favours **left-fist** imagery, with held-out AUC **0.62**, and separates the classes across roughly 0.8–2.3 s after the cue.
- **Electrode pattern:** **no correspondence with sensorimotor μ/β desynchronisation.** Its correlation with μ/β power at C3/C4 is about 0 (|ρ| ≤ 0.04). The strongest correlations are at temporal/frontal edge electrodes (T10 ρ = 0.19; Fp2, AF4, F8 ≈ 0.10–0.15). Those sites often carry muscle or eye activity. The feature *may* therefore partly reflect non-neural signal, which would need artifact control to check.

### 3. Activation patching (fold 1, 44 trial pairs)

Activations from a right-imagery trial are patched into a left-imagery trial, one layer and one 0.1 s token at a time.

| | Median recovery of logit difference per token |
|---|---|
| After layer 1 / layer 2 | ≈ **0.06** at every token |
| Embedding | ≈ 0.01 |
| Control (donor = another left trial) | ≈ 0.00 |

The evidence is **spread evenly over the trial** rather than concentrated in one time window. It becomes usable by the readout after the first transformer layer.

### 4. Feature ablation (fold 1, 62 correctly classified left trials)

Zeroing feature 80 reduces the target logit difference by **1.19**, about 20% of its mean of 5.96. For 20 control features matched on mean activation, the reduction is **0.08 ± 0.26**, so the feature is about 4 SD above the controls. No predictions flip.

This feature therefore has a specific causal effect *on the model's decision*.

### 5. FES/orthosis command replay (offline, held-out subjects, θ = 0.7)

| Set-up | Correct-side stimulation | Wrong-side stimulation | Fires during rest |
|---|---|---|---|
| Decoder as is | 0.58 | 0.37 | **0.92** |
| Calibrated + rest gate (γ = 0.5) | 0.07 | 0.03 | **0.05** |

- **Calibration:** the raw decoder is strongly overconfident. Calibration error (ECE) is 0.35 raw and **0.04** after temperature scaling. The temperature (7.9–37) is fitted on 3 training subjects held back per fold.
- **Rest detector:** CSP+LDA, imagery vs rest, held-out balanced accuracy 0.66.
- **Safety:** 0 violations of the safety limits in the replay.
- **Latency:** decision 2.5 s after the cue; inference ≈ 2.7 ms on a CPU.
- **Conclusion:** without calibration and a rest gate, the decoder would stimulate the wrong side on about a third of trials and fire during most rest periods. With both, false activations become rare, but the system then stimulates on only about 7% of trials. The decoder is not yet accurate enough for useful closed-loop control.

### 6. Decoder-performance drift forecaster (null result)

- **No drift to forecast:** decoder accuracy does not change across a session (slope +0.02, p = 0.68).
- **LSTM worse than a constant:** predicting accuracy over the next 5 trials, the LSTM is worse than predicting the training mean (MAE 0.237 vs 0.169, Wilcoxon p < 0.001).
- **Not fatigue:** EEGMMIDB has no fatigue ratings, so this tests *decoder-performance* drift only.

### 7. Safety stress test

- **Setup:** 160,000 random steps. Inputs include out-of-range values and NaN requests, impedance faults and emergency stops.
- **Result:** **0 violations** of the FES or tDCS limits: ≤ 2 mA, 30 s ramp, 20 min session, 4 s FES refractory period, and amplitude and pulse-width caps.
- **Scope:** this tests the software limits only. It says nothing about whether stimulation works.

---

## Figures (in `results/`)

| File | Shows |
|---|---|
| `fig_decoding.png` | Transformer vs CSP+LDA, per-fold points, chance line |
| `fig_confusion.png` | Confusion matrices (heatmaps), pooled over held-out folds |
| `fig_sae_feature.png` | Feature 80 time course (left vs right), plus μ/β correlation topomaps |
| `fig_sae_heatmap.png` | Heatmap: top 16 class-selective SAE features × time (right − left) |
| `fig_patching.png` | Heatmap: patching recovery by layer × token, with the control |
| `fig_ablation.png` | Feature 80 ablation vs 20 matched control features |
| `fig_fes_replay.png` | FES replay vs threshold: decoder as is vs calibrated + rest gate |
| `fig_drift.png` | Drift-forecast error: LSTM vs baselines, per subject |

All numbers are in `results/results.json` and `results/extension.json`. The raw arrays for re-plotting are in `results/arrays.npz`.

---

## How to run

```bash
pip install -r requirements.txt
python main.py            # safety tests + main analysis + extension + summary (~50-60 min on CPU)
python main.py --quick    # fast check on 10 subjects (numbers not for reporting)
python -m pytest tests    # safety tests only
```

Results are reproducible: the same seeds give the same per-fold accuracies.

## Repository layout

```text
main.py                    entry point: tests -> run_analysis -> run_extension -> summary
run_analysis.py            decoding, SAE, patching, ablation, 6 figures
run_extension.py           FES replay (+ calibration, rest gate), drift forecaster, safety stress test
src/
  data_loader_physio.py    EEGMMIDB loading (imagery and rest), Euclidean alignment
  model.py                 EEGTransformer (band-power tokens), residual-stream access
  sparse_autoencoder.py    SAE
  interpretability.py      activation patching, SAE feature ablation
  fes_controller.py        safety-limited FES command layer
  drift_forecaster.py      LSTM drift forecaster
  tdcs_safety.py           tDCS safety envelope (proposed)
  safety_fuzz.py           randomised safety stress tests
tests/test_safety.py
legacy/                    original untrained prototype, kept for reference only; do not report its output
```

## Limitations

- **Small sample:** 20 subjects, 45 imagery trials each. Fold-to-fold variation (±0.05) is as large as the gap between the models.
- **Fold 1 only:** the interpretability analyses (SAE, patching, ablation) are run on the fold-1 model and its 4 held-out subjects.
- **Possible artifacts:** the selected feature's correlations point to edge electrodes. Muscle or eye artifacts were not removed, and they may contribute.
- **Offline only:** everything closed-loop is offline replay or a software test. Nothing was delivered to a person.

## References

- Schalk G. et al. (2004). BCI2000: a general-purpose brain-computer interface system. *IEEE Trans Biomed Eng* 51(6).
- Goldberger A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23).
- He H. & Wu D. (2019). Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach. *IEEE Trans Biomed Eng* 67(2).
- Schirrmeister R. T. et al. (2017). Deep learning with convolutional neural networks for EEG decoding and visualization. *Hum Brain Mapp* 38(11).
- Bricken T. et al. (2023). Towards monosemanticity: decomposing language models with dictionary learning. *Transformer Circuits Thread*.
- Guo C. et al. (2017). On calibration of modern neural networks. *ICML*.
