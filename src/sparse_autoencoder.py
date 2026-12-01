import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseAutoencoder(nn.Module):
    """Sparse Autoencoder (SAE) for untangling residual stream superposition."""
    def __init__(self, d_model=64, expansion_factor=4):
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_model * expansion_factor
        
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.W_enc = nn.Parameter(torch.randn(d_model, self.d_sae) / (d_model ** 0.5))
        self.b_enc = nn.Parameter(torch.zeros(self.d_sae))
        self.W_dec = nn.Parameter(torch.randn(self.d_sae, d_model) / (self.d_sae ** 0.5))

    def forward(self, x):
        h_pre = torch.matmul(x - self.b_dec, self.W_enc) + self.b_enc
        h = F.relu(h_pre)
        x_reconstructed = torch.matmul(h, self.W_dec) + self.b_dec
        return x_reconstructed, h

    def compute_loss(self, x, x_recon, h, l1_coefficient=1e-3):
        recon_loss = F.mse_loss(x_recon, x)
        sparsity_loss = l1_coefficient * torch.sum(torch.abs(h), dim=-1).mean()
        total_loss = recon_loss + sparsity_loss
        return total_loss, recon_loss, sparsity_loss

    def encode(self, x):
        return F.relu(torch.matmul(x - self.b_dec, self.W_enc) + self.b_enc)

    def decode(self, h):
        return torch.matmul(h, self.W_dec) + self.b_dec

    @torch.no_grad()
    def normalize_decoder(self):
        """Unit-norm decoder directions, so the L1 penalty can't be dodged by shrinking h."""
        self.W_dec.div_(self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))
