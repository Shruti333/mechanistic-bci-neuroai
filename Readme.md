# Mechanistic interpretability of an EEG motor-imagery transformer

This project trains a small transformer to decode **left- vs right-fist motor imagery** from EEG. It then applies tools from language-model interpretability to see how the model reaches its decision:
- a **sparse autoencoder (SAE)**;
- **activation patching**;
- **feature ablation**;
- the **logit lens**.

Each is compared against controls, and everything is evaluated on **subjects the model never saw**. The decoder's output then drives a safety-limited closed-loop chain (FES, orthosis and tDCS controllers), tested **in simulation** on continuous recordings.

> **Model mechanisms are not brain mechanisms.** Patching and ablation show which *internal model activations* drive the model's output. They do not show that any brain circuit causes motor imagery. Where a model feature resembles a known EEG pattern, that is a correspondence, not evidence of a neural pathway.

---

## What was done and what is proposed

| | Status |
|---|---|
| Decoding on 104 held-out subjects, CSP+LDA baseline | **Done** |
| SAE on the residual stream (layers 1 and 2), fidelity check, one feature characterised | **Done** |
| Same analysis repeated in all 5 folds; ICA artifact re-test | **Done** |
| Decoder, baseline and SAE analysis retrained on ICA-cleaned data | **Done** |
| Activation patching (layer × time; per head / MLP) with same-class controls; logit lens | **Done** |
| Feature ablation (zero / mean / resample) vs 20 matched controls | **Done** |
| Superposition test | **Done (negative result)** |
| Drift forecaster (LSTM) vs baselines | **Done (negative result)** |
| Closed loop on continuous EEG: decoder → calibration → rest gate → FES / orthosis / tDCS controllers | **Done as simulation** (no device, no person) |
| Safety limits: randomised stress test + unit tests | **Done (software only)** |
| tDCS / FES / orthosis on hardware or people; fatigue forecasting; a validated tDCS policy | **Proposed**: needs a certified device, ethics approval and data with fatigue ratings |

---

## Data and evaluation

- **Dataset:** PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB v1.0.0; Schalk et al., 2004). Downloaded automatically through MNE.
- **Task:** runs 4, 8, 12 (motor *imagery*), **T1 = left fist vs T2 = right fist**.
- **Subjects:** **104** (all 109 except 88, 89, 92, 100 and 104, which are commonly excluded for recording irregularities). **4,680 trials** (2,360 left, 2,320 right); 64 channels, 160 Hz.
- **Pre-processing:** 8–30 Hz band-pass. Window 0.5–2.5 s after the cue. Per-subject Euclidean alignment (He & Wu, 2019), which uses no labels.
- **Split:** 5-fold **leave-subjects-out** (GroupKFold; about 21 test subjects per fold). Test subjects are never used for training, feature selection, temperature fitting or any other choice.
- **Metric:** balanced accuracy. Chance = 0.50.

## Model

- **Front end:** a temporal convolution (25 samples) and a spatial convolution (40 filters), then squaring, a 0.2 s average with a 0.1 s step, and a log. This gives **17 log band-power tokens** per trial.
- **Transformer:** 2-layer encoder (d = 64, 4 heads), mean-pooled, with a linear readout.
- **SAE:** 256 features, L1 = 1e-3, batch 256, 100 epochs. Chosen by reconstruction and sparsity only.
- **Feature selection:** the most class-selective SAE feature on **training** subjects; ties broken by Cohen's d. The model separates its own training trials almost perfectly, so ties are common.

---

## Results (held-out subjects)

### 1. Decoding

| Model | Balanced accuracy (mean ± SD over 5 folds) |
|---|---|
| CSP + LDA (baseline) | **0.691 ± 0.021** |
| Transformer | **0.656 ± 0.033** |
| Chance | 0.50 |

The transformer is well above chance and slightly below the CSP+LDA baseline.

Folds: transformer 0.632 / 0.612 / 0.677 / 0.656 / 0.704; CSP+LDA 0.696 / 0.656 / 0.709 / 0.683 / 0.713.

### 2. SAE and the selected feature (fold 1, 21 held-out subjects)

- **SAE quality:**
  - 0.94 of the variance reconstructed, about 36 active features per token.
  - Running the model on the SAE reconstruction keeps **98%** of its performance: accuracy 0.631 vs 0.632, 99.5% of predictions unchanged.
- **Feature #178** favours **left-fist** imagery:
  - held-out **AUC 0.67**, above 0.5 in **21 of 21** held-out subjects (median 0.63, range 0.53–0.91);
  - active across 0.7–2.3 s after the cue.
- **Electrode pattern:**
  - no correspondence with sensorimotor μ/β (C3/C4: |ρ| ≤ 0.06);
  - the strongest correlations are with β power at right frontal sites (AF8 −0.14, AF4 / F4 −0.12, Fp2 −0.11);
  - trials where it fires strongly have **lower 15–30 Hz power at edge electrodes** (down to −0.9 log units), with little change centrally;
  - this suggests a **muscle-related confound** rather than motor-imagery rhythms.

### 3. Activation patching (fold 1, 50 pairs; right-trial activations patched into a left trial)

| | Median recovery of the logit difference |
|---|---|
| Per 0.1 s token, after layer 1 or layer 2 | ≈ **0.06** at every token |
| Per token, embedding | ≈ 0.03 |
| Per component: layer-1 heads 0–3 / layer-1 MLP | 0.13 / 0.20 / 0.19 / 0.24 / 0.22 |
| Per component: layer-2 heads and MLP | ≈ 0.00 |
| Controls (donor = another left trial) | ≈ 0.00 |

**Logit lens** (readout applied after each stage): embedding 0.61 → layer 1 0.63 → layer 2 0.63. Mean-ablating any single head or MLP leaves accuracy unchanged (0.628–0.634).

**Conclusions:**
- The evidence is spread over the whole trial.
- Most of it is already present in the band-power front end.
- **Layer 1** integrates it redundantly across all heads.
- **Layer 2 contributes nothing measurable.**

### 4. Feature ablation (fold 1, 277 correctly classified left trials)

| Ablation of #178 | Drop | 20 matched controls | Distance from controls |
|---|---|---|---|
| Zero | **0.76** (12% of the mean 6.14) | 0.14 ± 0.17 | 3.6 SD |
| Mean | 0.22 | 0.11 ± 0.09 | 1.2 SD |
| Resample | 0.19 | 0.11 ± 0.09 | 0.9 SD |

Zeroing shows a specific effect. With in-distribution ablation the effect is within the control range. So the feature is a reliable readout of the class, but the model's decision is distributed across many features.

### 5. Robustness across folds and to artifact removal

- **ICA:** per subject, eye-like components (Fp1/Fp2 proxy) and muscle-like components (MNE `find_bads_muscle`, threshold 0.8) are removed. That is a median of 5 of 20 components; 0–15 per subject. The default threshold of 0.5 flagged up to 17 of 20, so it was not used.

| Fold | Feature | Held-out AUC | After ICA | Decoder, uncleaned → cleaned |
|---|---|---|---|---|
| 1 | #178 (left) | 0.665 | 0.663 | 0.632 → 0.615 |
| 2 | #170 (left) | 0.631 | 0.620 | 0.612 → 0.588 |
| 3 | #16 (right) | 0.737 | 0.733 | 0.677 → 0.663 |
| 4 | #243 (right) | 0.709 | 0.700 | 0.656 → 0.655 |
| 5 | #155 (left) | 0.744 | 0.734 | 0.704 → 0.695 |

- **Features survive cleaning:** each fold's AUC drops by at most 0.011. #178's ablation on cleaned data is unchanged (0.78 vs 0.14 ± 0.17).
- **Edge correlations were partly artifact:** edge sites outweigh central sites in 5 of 5 folds before cleaning, and in 2 of 5 after.
- **Features differ across folds:** their topographies do not match (mean similarity −0.17), and their time courses match only weakly (0.24). Every model has a robust class-selective feature, but not the same one.

### 5b. Models trained on ICA-cleaned data (`run_cleaned.py`)

The transformer, CSP+LDA and the SAE analysis were retrained on the cleaned data: same ICA, folds, seeds and settings, with the alignment estimated on the cleaned data (pseudo-inverse, because ICA removal lowers the rank).

| Decoding | Uncleaned | ICA-cleaned |
|---|---|---|
| Transformer | 0.656 ± 0.033 | **0.635 ± 0.019** |
| CSP + LDA | 0.691 ± 0.021 | **0.686 ± 0.021** |

| Fold | Feature | AUC | Top electrode | Sensorimotor correlation |
|---|---|---|---|---|
| 1 | #214 (right) | 0.66 | T10 | μ at C3 −0.05 |
| 2 | #231 (right) | 0.65 | **C3** | μ at C3 −0.09 |
| 3 | #255 (right) | 0.70 | **C5** | β at C3 −0.08 |
| 4 | #201 (left) | 0.67 | **C5** | μ at C3 +0.04 |
| 5 | #246 (left) | 0.67 | **CP4** | μ at C4 −0.06 |

- **Decoding is preserved**, so the decoders do not depend mainly on eye or muscle components.
- **The features move to the sensorimotor strip:**
  - top electrode at an edge site in 1 of 5 folds, down from 3 of 5;
  - edge sites outweigh central ones in 1 of 5 folds, down from 5 of 5.
- **The signs match contralateral μ/β desynchronisation in 5 of 5 folds**, but the correspondence is weak (|ρ| ≤ 0.09).
- **Fold-1 cleaned model (feature #214):**
  - above chance in 15 of 21 subjects;
  - zero ablation 1.9 SD above controls;
  - mean and resample ablation within the control range;
  - logit lens unchanged (0.615 → 0.620 → 0.619).

### 6. Superposition test (negative result)

| | Layer 1 | Layer 2 |
|---|---|---|
| Median class selectivity, residual dimensions vs SAE features | 0.149 vs 0.105 | 0.146 vs 0.104 |
| Accuracy from the single best unit, residual vs SAE | 0.624 vs 0.626 | 0.638 vs 0.624 |
| SAE features per residual dimension (median) | 42 | 32 |
| Mean \|cos\| between SAE feature directions (random: 0.10) | 0.25 | 0.27 |

Class information is readable from single residual dimensions and redundant across them. The SAE does not concentrate it, so superposition of the class signal was not found.

### 7. FES command replay, cue-locked (θ = 0.7)

| Set-up | Correct side | Wrong side | Fires during rest |
|---|---|---|---|
| Decoder as is | 0.63 | 0.32 | **0.94** |
| Calibrated only | 0.35 | 0.13 | 0.49 |
| Rest gate only | 0.45 | 0.24 | 0.34 |
| Calibrated + rest gate | **0.25** | **0.10** | **0.17** |

- **Calibration:** ECE 0.30 → **0.026** (temperatures 5.9–9.9, fitted on 3 held-back training subjects per fold).
- **Rest detector:** held-out balanced accuracy 0.68.
- **Safety:** 0 violations.
- **Inference:** about 2 ms per decision.

### 8. Simulated real-time closed loop

**Setup** (`src/realtime_sim.py`):
- each held-out subject's continuous recording is streamed with a **causal** 8–30 Hz filter;
- a label-free 60 s calibration sets the alignment;
- then every **0.25 s** the last 2 s goes through the decoder and rest detector, smoothed over 1 s;
- the outputs drive `SafeFESController`, `SafeOrthosisController` (graded assistance, rate-limited, switches side only through zero) and `SafeTDCS`;
- the tDCS request comes from the drift forecaster via a placeholder policy.

Totals: 104 subjects, 642 min, 128,308 decisions.

| Measure | Result |
|---|---|
| Stream decoding (cue periods) | balanced accuracy 0.61 |
| FES per trial: correct only / any wrong / none | 0.29 / 0.14 / 0.57 |
| FES false activations | 3.9 per minute of rest |
| Cue → first correct stimulation (median) | 2.65 s |
| Orthosis level: correct / wrong / rest | 0.068 / 0.033 / 0.065 |
| tDCS request | mean 0.18 mA, peak 1.0 mA |
| Compute per step | 3.0 ms |
| Safety violations (FES / orthosis / tDCS) | 0 / 0 / 0 |

The loop runs in real time with every limit held. The decoder and rest detector are not yet accurate enough for use with people. Nothing is stimulated, and the recorded EEG cannot respond to the commands.

### 9. Drift forecaster (negative result)

- **Within-session drift:** decoder accuracy rises slightly across a session (slope +0.065, p = 0.008). That is practice or familiarity, not fatigue.
- **LSTM vs baselines:** predicting accuracy over the next 5 trials, the LSTM (MAE 0.211) is worse than ridge regression (0.176) and a constant (0.186), Wilcoxon p < 10⁻¹¹.
- **Not fatigue:** EEGMMIDB has no fatigue ratings.

### 10. Safety stress test

- **Setup:** 260,000 random steps (NaN or out-of-range requests, impedance faults, emergency stops).
- **Result:** **0 violations** of the FES, orthosis or tDCS limits.
- **Unit tests:** 7 in `tests/test_safety.py`, all passing.

---

## Figures (in `results/`)

| File | Shows |
|---|---|
| `fig_decoding.png` | Transformer vs CSP+LDA, per-fold points, chance line |
| `fig_confusion.png` | Confusion matrices pooled over held-out folds |
| `fig_sae_feature.png` | Feature #178 time course + μ/β correlation topomaps |
| `fig_sae_heatmap.png` | Top 16 class-selective SAE features × time |
| `fig_feature_dashboard.png` | Feature #178: activation by class, per-subject AUC, spectrum of high- vs low-activation trials |
| `fig_feature_consistency.png` | Each fold's feature: topography before and after ICA, with AUC |
| `fig_patching.png` | Patching recovery, layer × token, vs control |
| `fig_components.png` | Logit lens; per-head/MLP patching and mean-ablation |
| `fig_ablation.png` | Zero ablation of #178 vs controls |
| `fig_ablation_variants.png` | Zero / mean / resample ablation vs controls |
| `fig_cleaned_comparison.png` | Cleaned-data models: decoding, edge-minus-central correlation per fold, fold-1 feature spectrum |
| `fig_cleaned_features.png` | Each cleaned-data model's feature: topography and AUC |
| `fig_superposition.png` | Superposition test, layer 2 |
| `fig_superposition_layers.png` | Superposition test, layers 1 and 2 |
| `fig_fes_replay.png` | Cue-locked FES replay vs threshold |
| `fig_realtime.png` | 90 s of the simulated real-time loop for one held-out subject |
| `fig_drift.png` | Drift-forecast error, LSTM vs baselines |

All numbers are in `results/results.json`, `sae_layer1.json`, `mech_extras.json`, `cleaned.json` and `extension.json`. The fold models are in `results/models/` (uncleaned) and `results/models_clean/` (ICA-cleaned).

---

## How to run

```bash
pip install -r requirements.txt
python main.py            # tests + all stages + summary (about 5 h on a 16-core CPU; downloads ~1 GB on first run)
python main.py --quick    # fast check on 10 subjects (numbers not for reporting)
python -m pytest tests    # safety tests only
```

Results are reproducible: the same seeds give the same per-fold accuracies. Later stages reuse the fold models saved by `run_analysis.py`.

## Repository layout

```text
main.py                    entry point: tests -> run_analysis -> run_sae_layer1 -> run_mech_extras -> run_cleaned -> run_extension -> summary
run_cleaned.py             transformer, CSP+LDA and SAE analysis retrained on ICA-cleaned data
run_analysis.py            decoding, SAE, patching, ablation, superposition test, 5-fold feature consistency, ICA re-test
run_sae_layer1.py          layer-1 SAE: superposition test, feature, ablation
run_mech_extras.py         ablation variants, SAE fidelity, logit lens, per-head/MLP patching, feature dashboard
run_extension.py           FES replay (+ calibration, rest gate), drift forecaster, safety stress test, real-time simulation
src/
  data_loader_physio.py    EEGMMIDB loading (epochs, continuous, ICA cleaning), Euclidean alignment
  model.py                 EEGTransformer (band-power tokens), residual-stream access
  sparse_autoencoder.py    SAE
  interpretability.py      activation patching, SAE feature ablation
  realtime_sim.py          simulated real-time closed loop
  fes_controller.py        safety-limited FES commands
  orthosis_controller.py   safety-limited graded orthosis assist
  tdcs_safety.py           tDCS safety envelope (proposed)
  drift_forecaster.py      LSTM drift forecaster
  safety_fuzz.py           randomised safety stress tests
tests/test_safety.py
legacy/                    original untrained prototype, kept for reference only; do not report its output
```

## Limitations

- **Decoder:** the transformer is slightly below CSP+LDA.
- **Fold 1 only for the detailed analyses:** the SAE dashboard, patching and component analyses use the fold-1 model. The consistency and ICA checks cover all 5 folds.
- **ICA threshold:** the muscle threshold was set stricter than MNE's default, and up to 15 of 20 components were removed in noisy subjects. With no real EOG or EMG channels, some artifact may remain.
- **Training data:** the headline models were trained on uncleaned data. The cleaned-data models (section 5b) are reported alongside them.
- **Simulation only:** everything closed-loop is simulation or software. The stream does not respond to stimulation, and the tDCS policy is a placeholder.
- **No fatigue data:** EEGMMIDB has no fatigue ratings.

## References

- Schalk G. et al. (2004). BCI2000: a general-purpose brain-computer interface system. *IEEE Trans Biomed Eng* 51(6).
- Goldberger A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23).
- He H. & Wu D. (2019). Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach. *IEEE Trans Biomed Eng* 67(2).
- Schirrmeister R. T. et al. (2017). Deep learning with convolutional neural networks for EEG decoding and visualization. *Hum Brain Mapp* 38(11).
- Bricken T. et al. (2023). Towards monosemanticity: decomposing language models with dictionary learning. *Transformer Circuits Thread*.
- Heimersheim S. & Nanda N. (2024). How to use and interpret activation patching. arXiv:2404.15255.
- Zhang F. & Nanda N. (2024). Towards best practices of activation patching in language models. *ICLR*.
- nostalgebraist (2020). Interpreting GPT: the logit lens. *LessWrong*.
- Guo C. et al. (2017). On calibration of modern neural networks. *ICML*.
- Gramfort A. et al. (2013). MEG and EEG data analysis with MNE-Python. *Front Neurosci* 7.
