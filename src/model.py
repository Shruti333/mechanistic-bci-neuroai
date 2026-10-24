import torch
import torch.nn as nn

class EEGTransformer(nn.Module):
    """Transformer Encoder model for multi-channel electrophysiological decoding."""
    def __init__(self, n_channels=64, n_times=160, n_classes=3, d_model=64, n_heads=4, n_layers=2):
        super().__init__()
        self.channel_projection = nn.Linear(n_channels, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, n_times, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.channel_projection(x)
        seq_len = x.size(1)
        x = x + self.pos_embedding[:, :seq_len, :]
        x = self.transformer_encoder(x)
        x_pooled = x.mean(dim=1)
        logits = self.classifier(x_pooled)
        return logits
