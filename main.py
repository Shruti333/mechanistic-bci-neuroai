import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader_physio import load_and_preprocess_physionet
from src.model import EEGTransformer
from src.sparse_autoencoder import SparseAutoencoder
from src.interpretability import ActivationPatcher
from src.closed_loop_controller import AIDrivenAnticipatoryController
from src.neurorehab_actuator import NeurorehabActuatorInterface

def plot_visualizations(h_latents, recovery_scores):
    plt.figure(figsize=(10, 3.5))
    sample_h = h_latents[0].detach().cpu().numpy()
    sns.heatmap(sample_h.T, cmap="viridis", cbar=True)
    plt.title("Sparse Autoencoder Monosemantic Latent Activations", fontsize=11, fontweight='bold')
    plt.xlabel("Temporal Time Steps", fontsize=10)
    plt.ylabel("SAE Latent Features", fontsize=10)
    plt.tight_layout()
    plt.savefig("sae_latent_heatmap.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 2.5))
    scores_np = recovery_scores.detach().cpu().numpy()
    sns.heatmap(scores_np, annot=True, cmap="mako", cbar=True, xticklabels=[f"Class {i}" for i in range(scores_np.shape[1])], yticklabels=["Trial Patching"])
    plt.title("Causal Activation Patching Recovery Scores", fontsize=11, fontweight='bold')
    plt.xlabel("Motor Imagery Classes", fontsize=10)
    plt.ylabel("Intervention", fontsize=10)
    plt.tight_layout()
    plt.savefig("causal_patching_heatmap.png", dpi=300)
    plt.close()
    print("\nSaved publication-grade visualizations: sae_latent_heatmap.png & causal_patching_heatmap.png")

def main():
    print("==================================================================")
    print("Initializing Closed-Loop Mechanistic NeuroAI & BCI Pipeline")
    print("==================================================================")

    dataset = load_and_preprocess_physionet(filepath="src/S001R04.edf")
    train_loader = DataLoader(dataset, batch_size=8, shuffle=True)
    sample_x, _ = dataset[0]
    n_channels, n_times = sample_x.shape[0], sample_x.shape[1]

    model = EEGTransformer(n_channels=n_channels, n_times=n_times, n_classes=3, d_model=64)
    sae = SparseAutoencoder(d_model=64, expansion_factor=4)
    ai_controller = AIDrivenAnticipatoryController(target_feature_idx=12)
    actuator = NeurorehabActuatorInterface()
    patcher = ActivationPatcher(model)

    print("\n[Step 1/3] Training EEG Transformer Encoder...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()

    print("\n[Step 2/3] Extracting Residual Stream & Training SAE...")
    model.eval()
    with torch.no_grad():
        all_inputs, _ = next(iter(train_loader))
        x_proj = model.channel_projection(all_inputs.transpose(1, 2)) + model.pos_embedding[:, :all_inputs.size(2), :]
        res_stream = model.transformer_encoder(x_proj)

    sae_optimizer = optim.Adam(sae.parameters(), lr=1e-3)
    for _ in range(10):
        sae_optimizer.zero_grad()
        recon, h = sae(res_stream)
        loss, _, _ = sae.compute_loss(res_stream, recon, h)
        loss.backward()
        sae_optimizer.step()

    _, h_latents = sae(res_stream)
    _, _, recovery_scores = patcher.causal_patching_experiment(all_inputs[0:1], all_inputs[1:2], "layer_0")
    plot_visualizations(h_latents, recovery_scores)

    print("\n[Step 3/3] Executing AI-Driven Closed-Loop Neurorehabilitation Stream...")
    print("-" * 95)
    with torch.no_grad():
        for idx, (inputs, _) in enumerate(train_loader):
            if idx >= 6:
                break
            logits = model(inputs)
            x_p = model.channel_projection(inputs.transpose(1, 2)) + model.pos_embedding[:, :inputs.size(2), :]
            r_stream = model.transformer_encoder(x_p)
            _, s_latents = sae(r_stream)

            decision = ai_controller.evaluate_and_adapt(logits, s_latents)
            rehab = actuator.compute_rehab_action(decision)

            print(f"Frame {idx+1} | Class: {decision['predicted_class']} "
                  f"| Conf: {decision['intent_confidence']:.2f} "
                  f"| AI Risk: {decision['ai_fatigue_risk']} "
                  f"| tDCS: {decision['adaptive_tDCS_mA']}mA "
                  f"| FES: {rehab['FES_amplitude_mA']}mA "
                  f"| Status: {decision['status']}")
    print("-" * 95)
    print("Pipeline Execution Completed Successfully.")

if __name__ == "__main__":
    main()
