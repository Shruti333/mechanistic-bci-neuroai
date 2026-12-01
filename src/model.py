import numpy as np
import torch
import torch.nn as nn


class PowerTokenizer(nn.Module):
    """ShallowConvNet-style front end: learned temporal + spatial filters, then log band power
    in short sliding windows. Each output token is the log power of F learned components in one
    time window, so the transformer works on band power (where motor-imagery ERD lives) rather
    than on raw zero-mean oscillations.
    """
    def __init__(self, n_channels, n_filters=40, kernel=25, pool=32, stride=16, dropout=0.3):
        super().__init__()
        self.kernel, self.pool, self.stride = kernel, pool, stride
        self.temporal = nn.Conv2d(1, n_filters, (1, kernel))
        self.spatial = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)
        self.drop = nn.Dropout(dropout)
        self.n_filters = n_filters

    def n_tokens(self, n_times):
        return (n_times - self.kernel + 1 - self.pool) // self.stride + 1

    def token_centers(self, n_times):
        """Centre sample index of the raw-signal span each token summarises."""
        return np.array([k * self.stride + (self.pool + self.kernel - 1) / 2 - 0.5
                         for k in range(self.n_tokens(n_times))])

    def forward(self, x):                      # x: (B, C, T)
        h = self.bn(self.spatial(self.temporal(x.unsqueeze(1))))   # (B, F, 1, T')
        h = nn.functional.avg_pool2d(h ** 2, (1, self.pool), (1, self.stride))
        h = torch.log(h.clamp_min(1e-6)).squeeze(2).transpose(1, 2)  # (B, n_tok, F)
        return self.drop(h)


class EEGTransformer(nn.Module):
    """Transformer Encoder model for multi-channel electrophysiological decoding.

    frontend="raw":   one token per EEG sample (linear channel projection).
    frontend="power": one token per ~0.2 s window of learned log band power (PowerTokenizer).

    Residual stream indexing: resid[0] = embedding (+ positional), resid[k] = output of layer k.
    """
    def __init__(self, n_channels=64, n_times=160, n_classes=3, d_model=64, n_heads=4, n_layers=2,
                 dropout=0.1, frontend="raw"):
        super().__init__()
        self.n_layers, self.frontend, self.n_times = n_layers, frontend, n_times
        if frontend == "power":
            self.tokenizer = PowerTokenizer(n_channels, dropout=dropout)
            self.channel_projection = nn.Linear(self.tokenizer.n_filters, d_model)
            n_tok = self.tokenizer.n_tokens(n_times)
        elif frontend == "raw":
            self.tokenizer = None
            self.channel_projection = nn.Linear(n_channels, d_model)
            n_tok = n_times
        else:
            raise ValueError(f"unknown frontend {frontend!r}")
        self.pos_embedding = nn.Parameter(torch.randn(1, n_tok, d_model) * (0.02 if frontend == "power" else 1.0))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers,
                                                         enable_nested_tensor=False)
        self.classifier = nn.Linear(d_model, n_classes)

    def token_times(self, times):
        """Time (s) of each residual-stream token, given the epoch's sample times."""
        times = np.asarray(times)
        if self.tokenizer is None:
            return times
        c = self.tokenizer.token_centers(len(times))
        return np.interp(c, np.arange(len(times)), times)

    def embed(self, x):
        h = x.transpose(1, 2) if self.tokenizer is None else self.tokenizer(x)
        h = self.channel_projection(h)
        return h + self.pos_embedding[:, :h.size(1), :]

    def run_from(self, h, layer):
        """Continue the forward pass from residual stream index `layer` and return logits."""
        for blk in self.transformer_encoder.layers[layer:]:
            h = blk(h)
        return self.classifier(h.mean(dim=1))

    def forward(self, x, return_resid=False):
        h = self.embed(x)
        resid = [h]
        for blk in self.transformer_encoder.layers:
            h = blk(h)
            resid.append(h)
        logits = self.classifier(h.mean(dim=1))
        return (logits, resid) if return_resid else logits
