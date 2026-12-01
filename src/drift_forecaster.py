"""LSTM forecaster of decoder-performance drift within a session.

At trial t it sees per-trial features of trials 0..t (all observable online in a cue-paced session,
because the cue says which hand was intended) and predicts the decoder's accuracy over the next
`horizon` trials. EEGMMIDB has no fatigue or attention ratings, so the target is decoder
performance, not fatigue.
"""
import numpy as np
import torch
import torch.nn as nn


class DriftLSTM(nn.Module):
    def __init__(self, n_features, hidden=16, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                        # x: (B, T, F) -> (B, T) predictions in [0, 1]
        h, _ = self.lstm(x)
        return torch.sigmoid(self.head(self.drop(h))).squeeze(-1)


def future_accuracy(correct, horizon):
    """target[t] = mean(correct[t+1 : t+1+horizon]); NaN where fewer than `horizon` trials remain."""
    n = len(correct)
    out = np.full(n, np.nan)
    for t in range(n - horizon):
        out[t] = correct[t + 1:t + 1 + horizon].mean()
    return out


def fit_drift_lstm(seqs, targets, masks, epochs=300, lr=3e-3, wd=1e-2, hidden=16, seed=0):
    """seqs: list of (T_i, F) arrays; targets/masks: lists of (T_i,) arrays. Full-batch, padded."""
    torch.manual_seed(seed)
    T = max(len(s) for s in seqs); F = seqs[0].shape[1]
    X = torch.zeros(len(seqs), T, F); Y = torch.zeros(len(seqs), T); M = torch.zeros(len(seqs), T)
    for i, (s, y, m) in enumerate(zip(seqs, targets, masks)):
        X[i, :len(s)] = torch.tensor(s, dtype=torch.float32)
        Y[i, :len(s)] = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
        M[i, :len(s)] = torch.tensor(m, dtype=torch.float32)
    model = DriftLSTM(F, hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = (((model(X) - Y) ** 2) * M).sum() / M.sum()
        loss.backward(); opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_drift(model, seq):
    return model(torch.tensor(seq, dtype=torch.float32)[None])[0].numpy()
