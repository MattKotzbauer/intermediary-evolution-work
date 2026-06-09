import numpy as np
import torch


def nback_batch(n_back=2, seq_len=50, batch=32, n_items=8):
    """N-back task. Returns x (T,B,n_items), y (T,B,1)."""
    seq = np.random.randint(0, n_items, (seq_len, batch))
    x = np.eye(n_items)[seq]  # (T, B, n_items)
    y = np.zeros((seq_len, batch, 1))
    for t in range(n_back, seq_len):
        y[t, :, 0] = (seq[t] == seq[t - n_back]).astype(float)
    return (torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            n_back)


def dmts_batch(delay=8, batch=32, stim_dim=8):
    """Delayed match-to-sample. Returns x, y, mask."""
    # Structure: sample(1 step) + delay + probe(1 step)
    sample = np.random.randint(0, 2, (batch, stim_dim)).astype(float)
    match = (np.random.rand(batch) > 0.5)
    probe = sample.copy()
    probe[~match] = np.random.randint(0, 2, (int((~match).sum()), stim_dim)).astype(float)
    # Sequence: [sample, blank*delay, probe]
    T = 1 + delay + 1
    x = np.zeros((T, batch, stim_dim + 1))  # extra dim for probe flag
    x[0, :, :stim_dim] = sample
    x[-1, :, :stim_dim] = probe
    x[-1, :, stim_dim] = 1.0  # probe flag
    y = np.zeros((T, batch, 1))
    y[-1, :, 0] = match.astype(float)
    mask = np.zeros((T, batch, 1))
    mask[-1, :, 0] = 1.0
    return (torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32))


def pattern_completion_batch(n_patterns=8, n_neurons=50, noise_rate=0.3, batch=32):
    """Pattern completion: present noisy pattern, output clean version."""
    patterns = np.random.randint(0, 2, (n_patterns, n_neurons)).astype(float) * 2 - 1
    idx = np.random.randint(0, n_patterns, batch)
    clean = patterns[idx]  # (B, n_neurons)
    noise_mask = np.random.rand(batch, n_neurons) < noise_rate
    noisy = clean.copy()
    noisy[noise_mask] *= -1
    # Single-step: present noisy, predict clean
    x = torch.tensor(noisy[:, np.newaxis, :], dtype=torch.float32).transpose(0, 1)  # (1,B,N)
    y = torch.tensor(clean[:, np.newaxis, :], dtype=torch.float32).transpose(0, 1)  # (1,B,N)
    return x, y, patterns
