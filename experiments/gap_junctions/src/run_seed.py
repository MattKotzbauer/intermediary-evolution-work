"""
Worker script: runs a single seed for all experiment conditions.
Usage: python run_seed.py <seed> <results_dir>
"""
import os
# Force single-threaded PyTorch to avoid overhead on small matrices
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
import json
import numpy as np
import torch
torch.set_num_threads(1)

# Add src to path
SRC = os.path.dirname(__file__)
sys.path.insert(0, SRC)

from rnn_gap import GapRNN
from tasks import nback_batch, dmts_batch
from evolution import genome_to_G, run_cmaes

# ─── Config (must match main script) ─────────────────────────────────────────
N_HIDDEN = 50
K_PAIRS = 200
POPSIZE = 20
MAXITER = 200
MAXITER_BPTT = 100
BPTT_INNER = 20
BPTT_FINAL = 200
ALPHA = 0.3
DEVICE = 'cpu'

# Fixed pair index — rebuilt from same seed 42
rng0 = np.random.RandomState(42)
upper_pairs = [(i, j) for i in range(N_HIDDEN) for j in range(i+1, N_HIDDEN)]
PAIR_IDX = [upper_pairs[k] for k in rng0.choice(len(upper_pairs), K_PAIRS, replace=False)]


def make_model(G, task, seed):
    torch.manual_seed(seed)
    n_in = 8 if task == 'nback' else 9
    m = GapRNN(n_in=n_in, n_hidden=N_HIDDEN, n_out=1, alpha=ALPHA).to(DEVICE)
    m.set_gap(G)
    return m


def eval_acc(model, task, n_eval=50):
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(n_eval):
            if task == 'nback':
                x, y, nb = nback_batch(n_back=2, seq_len=50, batch=64, n_items=8)
                x, y = x.to(DEVICE), y.to(DEVICE)
                out, _ = model(x)
                preds = (torch.sigmoid(out[nb:]) > 0.5).float()
                accs.append((preds == y[nb:]).float().mean().item())
            else:
                x, y, mask = dmts_batch(delay=8, batch=64)
                x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
                out, _ = model(x)
                preds = (torch.sigmoid(out[-1:]) > 0.5).float()
                accs.append((preds == y[-1:]).float().mean().item())
    return float(np.mean(accs))


def bptt(model, task, epochs):
    opt = torch.optim.Adam([model.W_syn, model.W_in, model.W_out, model.b], lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        if task == 'nback':
            x, y, nb = nback_batch(n_back=2, seq_len=40, batch=32, n_items=8)
        else:
            x, y, mask = dmts_batch(delay=8, batch=32)
        x, y = x.to(DEVICE), y.to(DEVICE)
        out, _ = model(x)
        if task == 'nback':
            loss = loss_fn(out[2:], y[2:])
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


def uniform_G(val=0.1):
    G = np.zeros((N_HIDDEN, N_HIDDEN))
    for i, j in PAIR_IDX:
        G[i, j] = val; G[j, i] = val
    return G


def get_trajectory(model, T=200):
    model.eval()
    with torch.no_grad():
        x, y, nb = nback_batch(n_back=2, seq_len=T, batch=1, n_items=8)
        x = x.to(DEVICE)
        _, h_seq = model(x)
    return h_seq[:, 0, :].cpu().numpy()


def fft_bands(h):
    T, N = h.shape
    powers = [np.abs(np.fft.rfft(h[:, n]))**2 for n in range(N)]
    avg = np.mean(powers, axis=0)
    total = avg.sum() + 1e-12
    freqs = np.fft.rfftfreq(T)
    f_max = freqs.max()
    return {
        'low':  float(avg[freqs < 0.1*f_max].sum() / total),
        'mid':  float(avg[(freqs >= 0.1*f_max) & (freqs < 0.4*f_max)].sum() / total),
        'high': float(avg[freqs >= 0.4*f_max].sum() / total),
        'spectrum': avg.tolist(),
        'freqs': freqs.tolist(),
    }


def graph_stats(G_mat):
    import networkx as nx
    G = G_mat.copy(); G[G < 1e-4] = 0
    n = G.shape[0]
    G_nx = nx.Graph()
    G_nx.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i+1, n):
            if G[i, j] > 0:
                G_nx.add_edge(i, j, weight=float(G[i, j]))
    degrees = [d for _, d in G_nx.degree()]
    cc = nx.average_clustering(G_nx, weight='weight') if G_nx.number_of_edges() > 0 else 0.0
    modularity = 0.0
    if G_nx.number_of_edges() > 0:
        try:
            comms = nx.community.greedy_modularity_communities(G_nx)
            modularity = float(nx.community.modularity(G_nx, comms))
        except Exception:
            pass
    return {
        'n_edges': G_nx.number_of_edges(),
        'total_weight': float(G.sum()),
        'mean_degree': float(np.mean(degrees)),
        'clustering': float(cc),
        'modularity': modularity,
    }


def er_stats(n, n_edges, total_weight, seed):
    rng = np.random.RandomState(seed + 9999)
    G = np.zeros((n, n))
    pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
    rng.shuffle(pairs)
    w = total_weight / n_edges if n_edges > 0 else 0.0
    for i, j in pairs[:n_edges]:
        G[i, j] = w; G[j, i] = w
    return graph_stats(G)


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    seed = int(sys.argv[1])
    results_dir = sys.argv[2]
    os.makedirs(results_dir, exist_ok=True)

    np.random.seed(seed)
    print(f"[Seed {seed}] Starting", flush=True)

    G_zero = np.zeros((N_HIDDEN, N_HIDDEN))
    G_rand = rand_G(seed * 1000 + 100)
    G_uni  = uniform_G()

    result = {'seed': seed}

    # ── Finding 1: N-back, no BPTT ──────────────────────────────────────────
    print(f"[Seed {seed}] F1: nback no-BPTT", flush=True)
    m_zero = make_model(G_zero, 'nback', seed)
    m_rand = make_model(G_rand, 'nback', seed)
    m_uni  = make_model(G_uni,  'nback', seed)
    result['f1_no_gap']     = eval_acc(m_zero, 'nback')
    result['f1_rand_gap']   = eval_acc(m_rand, 'nback')
    result['f1_uni_gap']    = eval_acc(m_uni, 'nback')

    genome_nb, fit_nb, hist_nb = run_cmaes(
        PAIR_IDX, N_HIDDEN, task='nback', sigma0=0.3, popsize=POPSIZE,
        maxiter=MAXITER, device=DEVICE, seed=seed, use_bptt=False, alpha=ALPHA, verbose=True
    )
    G_evol_nb = genome_to_G(genome_nb, N_HIDDEN, K_PAIRS, PAIR_IDX)
    m_evol_nb = make_model(G_evol_nb, 'nback', seed)
    result['f1_evol_gap']   = eval_acc(m_evol_nb, 'nback')
    result['f1_genome']     = genome_nb.tolist()
    result['f1_hist']       = hist_nb
    print(f"[Seed {seed}] F1: no={result['f1_no_gap']:.4f} rand={result['f1_rand_gap']:.4f} uni={result['f1_uni_gap']:.4f} evol={result['f1_evol_gap']:.4f}", flush=True)

    # ── Finding 1b: N-back, BPTT ────────────────────────────────────────────
    print(f"[Seed {seed}] F1b: nback BPTT", flush=True)
    m_z = make_model(G_zero, 'nback', seed); bptt(m_z, 'nback', BPTT_FINAL)
    result['f1b_no_gap']   = eval_acc(m_z, 'nback')

    m_r = make_model(G_rand, 'nback', seed); bptt(m_r, 'nback', BPTT_FINAL)
    result['f1b_rand_gap'] = eval_acc(m_r, 'nback')

    genome_nb_bptt, fit_nb_bptt, hist_nb_bptt = run_cmaes(
        PAIR_IDX, N_HIDDEN, task='nback', sigma0=0.3, popsize=POPSIZE,
        maxiter=MAXITER_BPTT, device=DEVICE, seed=seed, use_bptt=True,
        bptt_epochs=BPTT_INNER, alpha=ALPHA, verbose=True
    )
    G_evol_nb_bptt = genome_to_G(genome_nb_bptt, N_HIDDEN, K_PAIRS, PAIR_IDX)
    m_eb = make_model(G_evol_nb_bptt, 'nback', seed); bptt(m_eb, 'nback', BPTT_FINAL)
    result['f1b_evol_gap'] = eval_acc(m_eb, 'nback')
    result['f1b_genome']   = genome_nb_bptt.tolist()
    result['f1b_hist']     = hist_nb_bptt
    print(f"[Seed {seed}] F1b: no={result['f1b_no_gap']:.4f} rand={result['f1b_rand_gap']:.4f} evol={result['f1b_evol_gap']:.4f}", flush=True)

    # ── Finding 2: DMTS ─────────────────────────────────────────────────────
    print(f"[Seed {seed}] F2: DMTS", flush=True)
    m_dz = make_model(G_zero, 'dmts', seed); bptt(m_dz, 'dmts', BPTT_FINAL)
    result['f2_no_gap']   = eval_acc(m_dz, 'dmts')

    m_dr = make_model(G_rand, 'dmts', seed); bptt(m_dr, 'dmts', BPTT_FINAL)
    result['f2_rand_gap'] = eval_acc(m_dr, 'dmts')

    genome_dmts, fit_dmts, hist_dmts = run_cmaes(
        PAIR_IDX, N_HIDDEN, task='dmts', sigma0=0.3, popsize=POPSIZE,
        maxiter=MAXITER_BPTT, device=DEVICE, seed=seed, use_bptt=True,
        bptt_epochs=BPTT_INNER, alpha=ALPHA, verbose=True
    )
    G_evol_dmts = genome_to_G(genome_dmts, N_HIDDEN, K_PAIRS, PAIR_IDX)
    m_de = make_model(G_evol_dmts, 'dmts', seed); bptt(m_de, 'dmts', BPTT_FINAL)
    result['f2_evol_gap']  = eval_acc(m_de, 'dmts')
    result['f2_genome']    = genome_dmts.tolist()
    result['f2_hist']      = hist_dmts
    print(f"[Seed {seed}] F2: no={result['f2_no_gap']:.4f} rand={result['f2_rand_gap']:.4f} evol={result['f2_evol_gap']:.4f}", flush=True)

    # ── Finding 3: FFT ──────────────────────────────────────────────────────
    print(f"[Seed {seed}] F3: FFT", flush=True)
    # Use evolved nback (no-BPTT) model
    m_evol_nb2 = make_model(G_evol_nb, 'nback', seed)
    m_rand_nb  = make_model(G_rand, 'nback', seed)
    m_zero_nb  = make_model(G_zero, 'nback', seed)
    result['f3_evol']  = fft_bands(get_trajectory(m_evol_nb2))
    result['f3_rand']  = fft_bands(get_trajectory(m_rand_nb))
    result['f3_zero']  = fft_bands(get_trajectory(m_zero_nb))
    print(f"[Seed {seed}] F3: evol_mid={result['f3_evol']['mid']:.4f} rand_mid={result['f3_rand']['mid']:.4f}", flush=True)

    # ── Finding 4: Connectivity ─────────────────────────────────────────────
    print(f"[Seed {seed}] F4: Connectivity", flush=True)
    st_evol = graph_stats(G_evol_nb)
    st_er   = er_stats(N_HIDDEN, st_evol['n_edges'], st_evol['total_weight'], seed)
    result['f4_evol'] = st_evol
    result['f4_er']   = st_er
    print(f"[Seed {seed}] F4: evol Q={st_evol['modularity']:.4f} ER Q={st_er['modularity']:.4f}", flush=True)

    # ── Finding 5: No-syn gap ───────────────────────────────────────────────
    print(f"[Seed {seed}] F5: No-syn gap", flush=True)
    m_en  = make_model(G_evol_nb, 'nback', seed + 5000)  # fresh random W_syn
    m_zn  = make_model(G_zero,    'nback', seed + 5000)
    m_rn  = make_model(G_rand,    'nback', seed + 5000)
    result['f5_evol'] = eval_acc(m_en, 'nback')
    result['f5_zero'] = eval_acc(m_zn, 'nback')
    result['f5_rand'] = eval_acc(m_rn, 'nback')
    print(f"[Seed {seed}] F5: evol={result['f5_evol']:.4f} zero={result['f5_zero']:.4f} rand={result['f5_rand']:.4f}", flush=True)

    # ── Save ────────────────────────────────────────────────────────────────
    out_path = os.path.join(results_dir, f'seed_{seed}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"[Seed {seed}] DONE. Saved to {out_path}", flush=True)
