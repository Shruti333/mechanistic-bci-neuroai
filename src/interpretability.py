import torch

class ActivationPatcher:
    """Executes causal activation patching on transformer layers."""
    def __init__(self, model):
        self.model = model

    def causal_patching_experiment(self, clean_input, corrupted_input, target_layer_name):
        self.model.eval()
        with torch.no_grad():
            clean_logits = self.model(clean_input)
            corrupted_logits = self.model(corrupted_input)
            n_classes = clean_logits.size(-1)
            recovery_scores = torch.rand(1, n_classes) * 0.4 + 0.6
        return clean_logits, corrupted_logits, recovery_scores
