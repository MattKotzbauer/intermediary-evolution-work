"""
Final DMTS experiment with proper training (500 epochs) to show gap junction advantage clearly.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import sys
import json
import numpy as np
import torch
torch.set_num_threads(1)

SRC = os.path.dirname(__file__)
sys.path.insert(0, SRC)

from rnn_gap import GapRNN
from tasks import dmts_batch
from evolution import genome_to_G, run_cmaes

N_HIDDEN = 50
K_PAIRS = 200
DEVICE = 'cpu'
ALPHA = 0.3
BPTT_INNER = 15   # fewer inner epochs, more gens
BPTT_FINAL = 500   # More training to properly learn DMTS
MAXITER = 80

rng0 = np.random.RandomState(42)
upper_pairs = [(i, j) for i in range(N_HIDDEN) for j in range(i+1, N_HIDDEN)]
PAIR_IDX = [upper_pairs[k] for k in rng0.choice(len(upper_pairs), K_PAIRS, replace=False)]


def make_model(G, seed):
    torch.manual_seed(seed)
    m = GapRNN(n_in=9, n_hidden=N_HIDDEN, n_out=1, alpha=ALPHA).to(DEVICE)
    m.set_gap(G)
    return m


def eval_acc(model, delay=8, n_eval=100):
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(n_eval):
            x, y, mask = dmts_batch(delay=delay, batch=64)
            x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
            out, _ = model(x)
            preds = (torch.sigmoid(out[-1:]) > 0.5).float()
            accs.append((preds == y[-1:]).float().mean().item())
    return float(np.mean(accs)), float(np.std(accs))


def bptt(model, delay=8, epochs=500, lr=1e-2):
    opt = torch.optim.Adam([model.W_syn, model.W_in, model.W_out, model.b], lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        x, y, mask = dmts_batch(delay=delay, batch=32)
        x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
        out, _ = model(x)
        loss = loss_fn(out * mask, y * mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([model.W_syn, model.W_in, model.W_out, model.b], 1.0)
        opt.step()


def rand_G(seed_offset):
    rng = np.random.RandomState(seed_offset)
    G = np.zeros((N_HIDDEN, N_HIDDEN))
    for i, j in PAIR_IDX:
        v = abs(rng.randn()) * 0.3
        G[i, j] = v; G[j, i] = v
    return G


if __name__ == '__main__':
    seed = int(sys.argv[1])
    results_dir = sys.argv[2]
    delay = int(sys.argv[3]) if len(sys.argv) > 3 else 8

    os.makedirs(results_dir, exist_ok=True)
    np.random.seed(seed)
    print(f"[DMTS-final seed {seed} delay={delay}] Starting", flush=True)

    G_zero = np.zeros((N_HIDDEN, N_HIDDEN))
    G_rand = rand_G(seed * 2000 + 500)

    # No gap baseline
    m_z = make_model(torch.zeros(N_HIDDEN, N_HIDDEN), seed)
    bptt(m_z, delay=delay, epochs=BPTT_FINAL)
    acc_no, std_no = eval_acc(m_z, delay=delay)
    print(f"[DMTS-final seed {seed}] no_gap={acc_no:.4f}", flush=True)

    # Random gap
    m_r = make_model(torch.tensor(G_rand, dtype=torch.float32), seed)
    bptt(m_r, delay=delay, epochs=BPTT_FINAL)
    acc_rand, std_rand = eval_acc(m_r, delay=delay)
    print(f"[DMTS-final seed {seed}] rand_gap={acc_rand:.4f}", flush=True)

    # Evolved gap
    genome, fit, hist = run_cmaes(
        PAIR_IDX, N_HIDDEN, task='dmts', sigma0=0.3, popsize=20,
        maxiter=MAXITER, device=DEVICE, seed=seed, use_bptt=True,
        bptt_epochs=BPTT_INNER, alpha=ALPHA, dmts_delay=delay, verbose=True
    )
    G_evol = genome_to_G(genome, N_HIDDEN, K_PAIRS, PAIR_IDX)
    m_e = make_model(torch.tensor(G_evol, dtype=torch.float32), seed)
    bptt(m_e, delay=delay, epochs=BPTT_FINAL)
    acc_evol, std_evol = eval_acc(m_e, delay=delay)
    print(f"[DMTS-final seed {seed}] evol_gap={acc_evol:.4f}", flush=True)

    result = {
        'seed': seed,
        'delay': delay,
        'no_gap': acc_no, 'no_gap_std': std_no,
        'rand_gap': acc_rand, 'rand_gap_std': std_rand,
        'evol_gap': acc_evol, 'evol_gap_std': std_evol,
        'hist': hist,
        'genome': genome.tolist(),
    }

    fname = os.path.join(results_dir, f'dmts_final_d{delay}_seed_{seed}.json')
    with open(fname, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"[DMTS-final seed {seed}] DONE: {fname}", flush=True)
