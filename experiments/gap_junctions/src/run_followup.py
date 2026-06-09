"""
Follow-up experiments to strengthen results:
1. DMTS with longer delay (delay=12) — more variance in baseline, gap matters more
2. N-back harder (3-back) to check if gap helps with harder sequence
3. More DMTS seeds (5 more, seeds 5-9)
4. DMTS with 200 gens (not 100) for seeds 0-4
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
import json
import numpy as np
import torch
torch.set_num_threads(1)

SRC = os.path.dirname(__file__)
sys.path.insert(0, SRC)

from rnn_gap import GapRNN
from tasks import nback_batch, dmts_batch
from evolution import genome_to_G, run_cmaes

N_HIDDEN = 50
K_PAIRS = 200
DEVICE = 'cpu'
ALPHA = 0.3

rng0 = np.random.RandomState(42)
upper_pairs = [(i, j) for i in range(N_HIDDEN) for j in range(i+1, N_HIDDEN)]
PAIR_IDX = [upper_pairs[k] for k in rng0.choice(len(upper_pairs), K_PAIRS, replace=False)]


def make_model(G, task, seed):
    torch.manual_seed(seed)
    n_in = 8 if task == 'nback' else 9
    m = GapRNN(n_in=n_in, n_hidden=N_HIDDEN, n_out=1, alpha=ALPHA).to(DEVICE)
    m.set_gap(G)
    return m


def eval_acc(model, task, n_eval=50, dmts_delay=8, n_back=2):
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(n_eval):
            if task == 'nback':
                x, y, nb = nback_batch(n_back=n_back, seq_len=60, batch=64, n_items=8)
                x, y = x.to(DEVICE), y.to(DEVICE)
                out, _ = model(x)
                preds = (torch.sigmoid(out[nb:]) > 0.5).float()
                accs.append((preds == y[nb:]).float().mean().item())
            else:
                x, y, mask = dmts_batch(delay=dmts_delay, batch=64)
                x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
                out, _ = model(x)
                preds = (torch.sigmoid(out[-1:]) > 0.5).float()
                accs.append((preds == y[-1:]).float().mean().item())
    return float(np.mean(accs))


def bptt(model, task, epochs, dmts_delay=8, n_back=2):
    opt = torch.optim.Adam([model.W_syn, model.W_in, model.W_out, model.b], lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        if task == 'nback':
            x, y, nb = nback_batch(n_back=n_back, seq_len=40, batch=32, n_items=8)
        else:
            x, y, mask = dmts_batch(delay=dmts_delay, batch=32)
        x, y = x.to(DEVICE), y.to(DEVICE)
        out, _ = model(x)
        if task == 'nback':
            loss = loss_fn(out[n_back:], y[n_back:])
        else:
            mask = mask.to(DEVICE)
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
    variant = sys.argv[3] if len(sys.argv) > 3 else 'dmts_long_delay'

    os.makedirs(results_dir, exist_ok=True)
    np.random.seed(seed)

    result = {'seed': seed, 'variant': variant}

    if variant == 'dmts_long_delay':
        # DMTS with delay=12 for stronger gap junction effects
        DELAY = 12
        MAXITER = 200
        BPTT_INNER = 30
        BPTT_FINAL = 300

        print(f"[Seed {seed}] DMTS delay={DELAY}", flush=True)
        G_zero = np.zeros((N_HIDDEN, N_HIDDEN))
        G_rand = rand_G(seed * 1000 + 200)

        m_z = make_model(G_zero, 'dmts', seed)
        bptt(m_z, 'dmts', BPTT_FINAL, dmts_delay=DELAY)
        result['no_gap'] = eval_acc(m_z, 'dmts', dmts_delay=DELAY)

        m_r = make_model(G_rand, 'dmts', seed)
        bptt(m_r, 'dmts', BPTT_FINAL, dmts_delay=DELAY)
        result['rand_gap'] = eval_acc(m_r, 'dmts', dmts_delay=DELAY)

        genome, fit, hist = run_cmaes(
            PAIR_IDX, N_HIDDEN, task='dmts', sigma0=0.3, popsize=20,
            maxiter=MAXITER, device=DEVICE, seed=seed, use_bptt=True,
            bptt_epochs=BPTT_INNER, alpha=ALPHA, dmts_delay=DELAY, verbose=True
        )
        G_e = genome_to_G(genome, N_HIDDEN, K_PAIRS, PAIR_IDX)
        m_e = make_model(G_e, 'dmts', seed)
        bptt(m_e, 'dmts', BPTT_FINAL, dmts_delay=DELAY)
        result['evol_gap'] = eval_acc(m_e, 'dmts', dmts_delay=DELAY)
        result['hist'] = hist
        result['genome'] = genome.tolist()
        result['delay'] = DELAY

        print(f"[Seed {seed}] DMTS delay={DELAY}: no={result['no_gap']:.4f} rand={result['rand_gap']:.4f} evol={result['evol_gap']:.4f}", flush=True)

    elif variant == 'nback3':
        # 3-back task (harder)
        N_BACK = 3
        MAXITER = 200
        BPTT_INNER = 20
        BPTT_FINAL = 300

        print(f"[Seed {seed}] {N_BACK}-back", flush=True)
        G_zero = np.zeros((N_HIDDEN, N_HIDDEN))
        G_rand = rand_G(seed * 1000 + 300)

        m_z = make_model(G_zero, 'nback', seed)
        bptt(m_z, 'nback', BPTT_FINAL, n_back=N_BACK)
        result['no_gap'] = eval_acc(m_z, 'nback', n_back=N_BACK)

        m_r = make_model(G_rand, 'nback', seed)
        bptt(m_r, 'nback', BPTT_FINAL, n_back=N_BACK)
        result['rand_gap'] = eval_acc(m_r, 'nback', n_back=N_BACK)

        genome, fit, hist = run_cmaes(
            PAIR_IDX, N_HIDDEN, task='nback', sigma0=0.3, popsize=20,
            maxiter=MAXITER, device=DEVICE, seed=seed, use_bptt=True,
            bptt_epochs=BPTT_INNER, alpha=ALPHA, n_back=N_BACK, verbose=True
        )
        G_e = genome_to_G(genome, N_HIDDEN, K_PAIRS, PAIR_IDX)
        m_e = make_model(G_e, 'nback', seed)
        bptt(m_e, 'nback', BPTT_FINAL, n_back=N_BACK)
        result['evol_gap'] = eval_acc(m_e, 'nback', n_back=N_BACK)
        result['hist'] = hist
        result['n_back'] = N_BACK

        print(f"[Seed {seed}] 3-back: no={result['no_gap']:.4f} rand={result['rand_gap']:.4f} evol={result['evol_gap']:.4f}", flush=True)

    fname = os.path.join(results_dir, f'{variant}_seed_{seed}.json')
    with open(fname, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"[Seed {seed}] Done: {fname}", flush=True)
