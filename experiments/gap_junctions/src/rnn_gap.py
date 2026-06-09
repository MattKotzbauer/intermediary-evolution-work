import torch
import torch.nn as nn
import numpy as np


class GapRNN(nn.Module):
    def __init__(self, n_in, n_hidden, n_out, alpha=0.3):
        super().__init__()
        self.n_hidden = n_hidden
        self.alpha = alpha
        self.W_syn = nn.Parameter(torch.randn(n_hidden, n_hidden) * 0.1)
        self.W_in = nn.Parameter(torch.randn(n_hidden, n_in) * 0.1)
        self.W_out = nn.Parameter(torch.randn(n_out, n_hidden) * 0.1)
        self.b = nn.Parameter(torch.zeros(n_hidden))
        # G_gap is NOT a parameter — it's set externally from the genome
        self.register_buffer('G_gap', torch.zeros(n_hidden, n_hidden))
        # precompute degree for gap current
        self._update_degree()

    def set_gap(self, G):
        """Set gap junction matrix. G should be symmetric, non-negative, zero diagonal."""
        if isinstance(G, np.ndarray):
            G = torch.tensor(G, dtype=torch.float32)
        self.G_gap = G.to(next(self.parameters()).device)
        self._update_degree()

    def _update_degree(self):
        self.register_buffer('G_degree', self.G_gap.sum(dim=1))

    def gap_current(self, h):
        # h: (batch, n_hidden)
        # gap_current_i = sum_j G[i,j]*(h_j - h_i) = (G@h) - diag(degree)*h
        return h @ self.G_gap.T - h * self.G_degree.unsqueeze(0)

    def forward(self, x_seq, h0=None):
        # x_seq: (T, batch, n_in)
        T, B, _ = x_seq.shape
        h = torch.zeros(B, self.n_hidden, device=x_seq.device) if h0 is None else h0
        outputs = []
        for t in range(T):
            inp = x_seq[t] @ self.W_in.T + self.b
            rec = h @ self.W_syn.T
            gap = self.gap_current(h)
            h = (1 - self.alpha) * h + self.alpha * torch.tanh(rec + gap + inp)
            outputs.append(h)
        h_seq = torch.stack(outputs, dim=0)  # (T, B, n_hidden)
        out = h_seq @ self.W_out.T  # (T, B, n_out)
        return out, h_seq
