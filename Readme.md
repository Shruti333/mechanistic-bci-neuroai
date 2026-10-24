# Closed-Loop Mechanistic NeuroAI & BCI Pipeline

A production-grade, research-oriented framework merging **Mechanistic Interpretability (Sparse Autoencoders & Causal Activation Patching)** with **AI-Driven Closed-Loop Brain-Computer Interfaces (BCIs)** and **Adaptive Neurorehabilitation**.

---

## 🧠 Project Architecture & Scientific Motivation

Modern brain-computer interfaces (BCIs) and neurostimulation devices frequently operate as black boxes—decoding motor intent without understanding the underlying neural representations, and reacting *after* cognitive fatigue or signal breakdown occurs. 

This repository implements an end-to-end computational pipeline that bridges deep learning interpretability with clinical neuromodulation:
1. **Neural Intent Decoding:** Uses a multi-channel temporal Transformer Encoder to classify motor imagery tasks from high-dimensional electrophysiological recordings (PhysioNet).
2. **Dictionary Learning via Sparse Autoencoders (SAEs):** Decomposes entangled residual stream states into sparse, monosemantic (single-concept) latent feature biomarkers.
3. **Causal Circuit Localization:** Implements activation patching (mediation analysis) to map exact token-layer computational bottlenecks.
4. **AI-Driven Anticipatory Closed-Loop Control:** Employs an LSTM-based latent trajectory forecaster to predict cognitive fatigue or intent drift *proactively*, titrating neuromodulation parameters ($tDCS$) before performance drops.
5. **Neurorehabilitation Actuation:** Translates AI control states into physical clinical parameters, driving real-time Functional Electrical Stimulation (FES) and robotic orthotic support.

---

## 🗂️ Repository Structure

```text
mechanistic-bci-pipeline/
├── src/
│   ├── __init__.py
│   ├── data_loader_physio.py      # EDF/PhysioNet bandpass filtering & PyTorch datasets
│   ├── model.py                   # Multi-channel EEG Transformer encoder
│   ├── sparse_autoencoder.py      # L1-penalized SAE with unit-norm constraints
│   ├── interpretability.py        # Causal activation patching experimental harness
│   ├── closed_loop_controller.py  # AI-driven LSTM latent trajectory forecaster & controller
│   └── neurorehab_actuator.py     # Clinical FES & robotic orthotic translation layer
├── main.py                        # End-to-end CLI execution & visualization script
├── requirements.txt               # Python package dependencies
├── sae_latent_heatmap.png         # Generated monosemantic feature activation plot
└── causal_patching_heatmap.png    # Generated causal logit recovery score plotgit 