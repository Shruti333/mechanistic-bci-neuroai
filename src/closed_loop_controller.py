import torch
import torch.nn as nn

class LatentTrajectoryPredictor(nn.Module):
    """AI forecasting model predicting future cognitive fatigue."""
    def __init__(self, d_sae=256, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=d_sae, hidden_size=hidden_dim, batch_first=True)
        self.predictor = nn.Linear(hidden_dim, 1)

    def forward(self, sae_latent_sequence):
        lstm_out, _ = self.lstm(sae_latent_sequence)
        final_step = lstm_out[:, -1, :]
        risk_score = torch.sigmoid(self.predictor(final_step))
        return risk_score

class AIDrivenAnticipatoryController:
    """Proactive closed-loop controller using SAE latent forecasting."""
    def __init__(self, target_feature_idx=12):
        self.target_feature_idx = target_feature_idx
        self.forecaster = LatentTrajectoryPredictor(d_sae=256, hidden_dim=64)
        self.history_buffer = []
        self.current_tdcs_mA = 0.0

    def evaluate_and_adapt(self, intent_logits, sae_latents):
        # Store batch mean of latent states for trajectory tracking
        self.history_buffer.append(sae_latents.detach().cpu())
        if len(self.history_buffer) > 5:
            self.history_buffer.pop(0)

        ai_risk_score = 0.0
        if len(self.history_buffer) == 5:
            sequence_tensor = torch.cat(self.history_buffer, dim=1)
            with torch.no_grad():
                ai_risk_score = self.forecaster(sequence_tensor).mean().item()

        probs = torch.softmax(intent_logits, dim=-1)
        max_prob, predicted_class = torch.max(probs, dim=-1)
        
        # Safely convert batch tensors to scalars using mean or first element
        mean_confidence = max_prob.mean().item()
        primary_class = predicted_class[0].item()
        
        status = "AI_MONITORING_OPTIMAL"
        if ai_risk_score > 0.70:
            self.current_tdcs_mA = min(2.0, self.current_tdcs_mA + 0.4)
            status = "AI_ANTICIPATORY_BOOST_ENGAGED"
        elif ai_risk_score < 0.30 and mean_confidence > 0.80:
            self.current_tdcs_mA = max(0.0, self.current_tdcs_mA - 0.2)
            status = "AI_OPTIMIZED_HOMEOSTASIS"

        return {
            "predicted_class": primary_class,
            "intent_confidence": round(mean_confidence, 3),
            "ai_fatigue_risk": round(ai_risk_score, 3),
            "adaptive_tDCS_mA": round(self.current_tdcs_mA, 3),
            "status": status
        }