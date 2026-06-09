"""
Main experiment script for gap junction evolution study.
Findings:
  1. N-back accuracy: evolved vs no-gap vs random gap (with/without BPTT)
  2. DMTS accuracy: evolved vs no-gap
  3. FFT oscillatory power: evolved vs random gap
  4. Connectivity structure: modularity of evolved G_gap vs random
  5. Gap junctions without learning: evolved G_gap + random W_syn vs no G_gap + random W_syn

Parallelized: each seed runs in its own process.
"""

import sys
import os
import json
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from multiprocessing import Pool

# Add src to path
SRC = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, SRC)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

from rnn_gap import GapRNN
from tasks import nback_batch, dmts_batch
from evolution import genome_to_G, evaluate_genome, run_cmaes

# ─── Config ───────────────────────────────────────────────────────────────────
N_HIDDEN = 50
K_PAIRS = 200
N_SEEDS = 5
POPSIZE = 20
MAXITER = 200        # 200 gens for no-BPTT (fast), 100 for BPTT
MAXITER_BPTT = 100   # 100 gens for BPTT experiments
BPTT_EPOCHS_INNER = 20  # BPTT steps inside each CMA-ES eval
BPTT_EPOCHS_FINAL = 200  # Final fine-tuning epochs
ALPHA = 0.3
DEVICE = 'cpu'  # CPU is sufficient for N=50, easier to parallelize
N_PARALLEL = min(5, os.cpu_count() or 4)  # run seeds in parallel

print(f"Device: {DEVICE}, N_parallel: {N_PARALLEL}", flush=True)

# Build fixed random pair index (same across all experiments)
rng0 = np.random.RandomState(42)
upper_pairs = [(i, j) for i in range(N_HIDDEN) for j in range(i+1, N_HIDDEN)]
PAIR_IDX = [upper_pairs[k] for k in rng0.choice(len(upper_pairs), K_PAIRS, replace=False)]


# ─── Utility ──────────────────────────────────────────────────────────────────
def make_model_with_G(G, task, seed, alpha=ALPHA):
    torch.manual_seed(seed)
    n_in = 8 if task == 'nback' else 9
    model = GapRNN(n_in=n_in, n_hidden=N_HIDDEN, n_out=1, alpha=alpha).to(DEVICE)
    model.set_gap(G)
    return model


def final_eval(model, task, n_eval=50, n_back=2, dmts_delay=8):
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(n_eval):
            if task == 'nback':
                x, y, nb = nback_batch(n_back=n_back, seq_len=50, batch=64, n_items=8)
                x, y = x.to(DEVICE), y.to(DEVICE)
                out, _ = model(x)
                preds = (torch.sigmoid(out[nb:]) > 0.5).float()
                acc = (preds == y[nb:]).float().mean().item()
            else:
                x, y, mask = dmts_batch(delay=dmts_delay, batch=64)
                x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
                out, _ = model(x)
                preds = (torch.sigmoid(out[-1:]) > 0.5).float()
                acc = (preds == y[-1:]).float().mean().item()
            accs.append(acc)
    return float(np.mean(accs)), float(np.std(accs))


def train_bptt(model, task, epochs=200, lr=1e-2, n_back=2, dmts_delay=8):
    optimizer = torch.optim.Adam(
        [model.W_syn, model.W_in, model.W_out, model.b], lr=lr
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        if task == 'nback':
            x, y, nb = nback_batch(n_back=n_back, seq_len=40, batch=32, n_items=8)
        else:
            x, y, mask = dmts_batch(delay=dmts_delay, batch=32)
        x, y = x.to(DEVICE), y.to(DEVICE)
        out, _ = model(x)
        if task == 'nback':
            loss = criterion(out[nb:], y[nb:])
        else:
            mask = mask.to(DEVICE)
            loss = criterion(out * mask, y * mask)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([model.W_syn, model.W_in, model.W_out, model.b], 1.0)
        optimizer.step()


def make_random_G(seed):
    rng = np.random.RandomState(seed + 100)
    G = np.zeros((N_HIDDEN, N_HIDDEN))
    for i, j in PAIR_IDX:
        v = abs(rng.randn()) * 0.3
        G[i, j] = v
        G[j, i] = v
    return G


def make_uniform_G(val=0.1):
    G = np.zeros((N_HIDDEN, N_HIDDEN))
    for i, j in PAIR_IDX:
        G[i, j] = val
        G[j, i] = val
    return G


# ─── Per-seed workers ─────────────────────────────────────────────────────────

def worker_nback_no_bptt(seed):
    """Finding 1: N-back, no BPTT."""
    sys.path.insert(0, SRC)
    np.random.seed(seed)

    G_zero = np.zeros((N_HIDDEN, N_HIDDEN))
    G_rand = make_random_G(seed)
    G_uni = make_uniform_G()

    m_nogap = make_model_with_G(G_zero, 'nback', seed)
    m_rand = make_model_with_G(G_rand, 'nback', seed)
    m_uni = make_model_with_G(G_uni, 'nback', seed)

    acc_nogap, _ = final_eval(m_nogap, 'nback')
    acc_rand, _ = final_eval(m_rand, 'nback')
    acc_uni, _ = final_eval(m_uni, 'nback')

    genome, fit, hist = run_cmaes(
        PAIR_IDX, N_HIDDEN, task='nback', sigma0=0.3, popsize=POPSIZE,
        maxiter=MAXITER, device=DEVICE, seed=seed, use_bptt=False, alpha=ALPHA, verbose=False
    )
    G_evol = genome_to_G(genome, N_HIDDEN, K_PAIRS, PAIR_IDX)
    m_evol = make_model_with_G(G_evol, 'nback', seed)
    acc_evol, _ = final_eval(m_evol, 'nback')

    print(f"[F1 no-BPTT seed {seed}] no_gap={acc_nogap:.4f} rand={acc_rand:.4f} uni={acc_uni:.4f} evol={acc_evol:.4f}", flush=True)
    return {
        'seed': seed,
        'no_gap': acc_nogap,
        'random_gap': acc_rand,
        'uniform_gap': acc_uni,
        'evolved_gap': acc_evol,
        'fitness_history': hist,
        'genome': genome.tolist(),
    }


def worker_nback_bptt(seed):
    """Finding 1b: N-back, with BPTT."""
    sys.path.insert(0, SRC)
    np.random.seed(seed)

    G_zero = np.zeros((N_HIDDEN, N_HIDDEN))
    G_rand = make_random_G(seed)

    m_nogap = make_model_with_G(G_zero, 'nback', seed)
    train_bptt(m_nogap, 'nback', epochs=BPTT_EPOCHS_FINAL)
    acc_nogap, _ = final_eval(m_nogap, 'nback')

    m_rand = make_model_with_G(G_rand, 'nback', seed)
    train_bptt(m_rand, 'nback', epochs=BPTT_EPOCHS_FINAL)
    acc_rand, _ = final_eval(m_rand, 'nback')

    genome, fit, hist = run_cmaes(
        PAIR_IDX, N_HIDDEN, task='nback', sigma0=0.3, popsize=POPSIZE,
        maxiter=MAXITER_BPTT, device=DEVICE, seed=seed, use_bptt=True,
        bptt_epochs=BPTT_EPOCHS_INNER, alpha=ALPHA, verbose=False
    )
    G_evol = genome_to_G(genome, N_HIDDEN, K_PAIRS, PAIR_IDX)
    m_evol = make_model_with_G(G_evol, 'nback', seed)
    train_bptt(m_evol, 'nback', epochs=BPTT_EPOCHS_FINAL)
    acc_evol, _ = final_eval(m_evol, 'nback')

    print(f"[F1b BPTT seed {seed}] no_gap={acc_nogap:.4f} rand={acc_rand:.4f} evol={acc_evol:.4f}", flush=True)
    return {
        'seed': seed,
        'no_gap': acc_nogap,
        'random_gap': acc_rand,
        'evolved_gap': acc_evol,
        'fitness_history': hist,
    }


def worker_dmts(seed):
    """Finding 2: DMTS."""
    sys.path.insert(0, SRC)
    np.random.seed(seed)

    G_zero = np.zeros((N_HIDDEN, N_HIDDEN))
    G_rand = make_random_G(seed)

    m_nogap = make_model_with_G(G_zero, 'dmts', seed)
    train_bptt(m_nogap, 'dmts', epochs=BPTT_EPOCHS_FINAL)
    acc_nogap, _ = final_eval(m_nogap, 'dmts')

    m_rand = make_model_with_G(G_rand, 'dmts', seed)
    train_bptt(m_rand, 'dmts', epochs=BPTT_EPOCHS_FINAL)
    acc_rand, _ = final_eval(m_rand, 'dmts')

    genome, fit, hist = run_cmaes(
        PAIR_IDX, N_HIDDEN, task='dmts', sigma0=0.3, popsize=POPSIZE,
        maxiter=MAXITER_BPTT, device=DEVICE, seed=seed, use_bptt=True,
        bptt_epochs=BPTT_EPOCHS_INNER, alpha=ALPHA, n_in=9, verbose=False
    )
    G_evol = genome_to_G(genome, N_HIDDEN, K_PAIRS, PAIR_IDX)
    m_evol = make_model_with_G(G_evol, 'dmts', seed)
    train_bptt(m_evol, 'dmts', epochs=BPTT_EPOCHS_FINAL)
    acc_evol, _ = final_eval(m_evol, 'dmts')

    print(f"[F2 DMTS seed {seed}] no_gap={acc_nogap:.4f} rand={acc_rand:.4f} evol={acc_evol:.4f}", flush=True)
    return {
        'seed': seed,
        'no_gap': acc_nogap,
        'random_gap': acc_rand,
        'evolved_gap': acc_evol,
        'fitness_history': hist,
        'genome': genome.tolist(),
    }


# ─── Analysis helpers ─────────────────────────────────────────────────────────

def get_trajectory(model, T=200):
    model.eval()
    with torch.no_grad():
        x, y, nb = nback_batch(n_back=2, seq_len=T, batch=1, n_items=8)
        x = x.to(DEVICE)
        out, h_seq = model(x)
    return h_seq[:, 0, :].cpu().numpy()


def fft_band_power(h_traj):
    T, N = h_traj.shape
    powers = []
    for n in range(N):
        fft_vals = np.fft.rfft(h_traj[:, n])
        powers.append(np.abs(fft_vals) ** 2)
    avg_power = np.mean(powers, axis=0)
    total = avg_power.sum() + 1e-12
    freqs = np.fft.rfftfreq(T)
    f_max = freqs.max()
    low_mask = freqs < 0.1 * f_max
    mid_mask = (freqs >= 0.1 * f_max) & (freqs < 0.4 * f_max)
    high_mask = freqs >= 0.4 * f_max
    return {
        'low': float(avg_power[low_mask].sum() / total),
        'mid': float(avg_power[mid_mask].sum() / total),
        'high': float(avg_power[high_mask].sum() / total),
        'power_spectrum': avg_power.tolist(),
        'freqs': freqs.tolist(),
    }


def graph_stats(G_matrix):
    import networkx as nx
    G_thr = G_matrix.copy()
    G_thr[G_thr < 1e-4] = 0
    n = G_thr.shape[0]
    edges = []
    for i in range(n):
        for j in range(i+1, n):
            if G_thr[i, j] > 0:
                edges.append((i, j, {'weight': float(G_thr[i, j])}))
    G_nx = nx.Graph()
    G_nx.add_nodes_from(range(n))
    G_nx.add_edges_from(edges)
    degrees = [d for _, d in G_nx.degree()]
    cc = nx.average_clustering(G_nx, weight='weight') if G_nx.number_of_edges() > 0 else 0.0
    if G_nx.number_of_edges() > 0:
        try:
            communities = nx.community.greedy_modularity_communities(G_nx)
            modularity = nx.community.modularity(G_nx, communities)
        except Exception:
            modularity = 0.0
    else:
        modularity = 0.0
    return {
        'n_edges': G_nx.number_of_edges(),
        'total_weight': float(G_thr.sum()),
        'mean_degree': float(np.mean(degrees)),
        'degree_std': float(np.std(degrees)),
        'clustering_coeff': float(cc),
        'modularity': float(modularity),
    }


def random_er_graph_stats(n, n_edges, total_weight, seed=0):
    rng = np.random.RandomState(seed)
    G_rand = np.zeros((n, n))
    pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
    rng.shuffle(pairs)
    added = 0
    for i, j in pairs:
        if added >= n_edges:
            break
        w = total_weight / n_edges if n_edges > 0 else 0.0
        G_rand[i, j] = w
        G_rand[j, i] = w
        added += 1
    return graph_stats(G_rand)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    t_start = time.time()

    # ── Quick validation ──────────────────────────────────────────────────────
    print("=== VALIDATION RUN (5 gens) ===", flush=True)
    val_genome, val_fit, _ = run_cmaes(
        PAIR_IDX, N_HIDDEN, task='nback', sigma0=0.3, popsize=10, maxiter=5,
        device=DEVICE, seed=0, use_bptt=False, alpha=ALPHA, verbose=True
    )
    print(f"Validation OK. Best acc: {-val_fit:.4f}", flush=True)

    # ── Finding 1: N-back, no BPTT (parallel over seeds) ─────────────────────
    print(f"\n=== FINDING 1: N-back, no BPTT (parallel, {N_SEEDS} seeds) ===", flush=True)
    with Pool(processes=N_PARALLEL) as pool:
        nback_no_bptt_results = pool.map(worker_nback_no_bptt, range(N_SEEDS))
    nback_no_bptt_results.sort(key=lambda r: r['seed'])

    with open(os.path.join(RESULTS_DIR, 'nback_no_bptt_interim.json'), 'w') as f:
        json.dump(nback_no_bptt_results, f, indent=2)
    print(f"Elapsed: {(time.time()-t_start)/60:.1f}min", flush=True)

    # ── Finding 1b: N-back, BPTT (parallel over seeds) ───────────────────────
    print(f"\n=== FINDING 1b: N-back, BPTT (parallel, {N_SEEDS} seeds) ===", flush=True)
    with Pool(processes=N_PARALLEL) as pool:
        nback_bptt_results = pool.map(worker_nback_bptt, range(N_SEEDS))
    nback_bptt_results.sort(key=lambda r: r['seed'])

    with open(os.path.join(RESULTS_DIR, 'nback_bptt_interim.json'), 'w') as f:
        json.dump(nback_bptt_results, f, indent=2)
    print(f"Elapsed: {(time.time()-t_start)/60:.1f}min", flush=True)

    # ── Finding 2: DMTS (parallel over seeds) ────────────────────────────────
    print(f"\n=== FINDING 2: DMTS (parallel, {N_SEEDS} seeds) ===", flush=True)
    with Pool(processes=N_PARALLEL) as pool:
        dmts_results = pool.map(worker_dmts, range(N_SEEDS))
    dmts_results.sort(key=lambda r: r['seed'])

    with open(os.path.join(RESULTS_DIR, 'dmts_results.json'), 'w') as f:
        json.dump(dmts_results, f, indent=2)
    print(f"Elapsed: {(time.time()-t_start)/60:.1f}min", flush=True)

    # ── Finding 3: FFT analysis ────────────────────────────────────────────────
    print("\n=== FINDING 3: FFT Analysis ===", flush=True)
    fft_results = []
    for s in range(N_SEEDS):
        genome = np.array(nback_no_bptt_results[s]['genome'])
        G_evol = genome_to_G(genome, N_HIDDEN, K_PAIRS, PAIR_IDX)
        G_rand = make_random_G(s)
        G_zero = np.zeros((N_HIDDEN, N_HIDDEN))

        m_evol = make_model_with_G(G_evol, 'nback', s)
        m_rand = make_model_with_G(G_rand, 'nback', s)
        m_zero = make_model_with_G(G_zero, 'nback', s)

        h_evol = get_trajectory(m_evol)
        h_rand = get_trajectory(m_rand)
        h_zero = get_trajectory(m_zero)

        bp_evol = fft_band_power(h_evol)
        bp_rand = fft_band_power(h_rand)
        bp_zero = fft_band_power(h_zero)

        fft_results.append({
            'seed': s,
            'evolved': {k: v for k, v in bp_evol.items() if k != 'power_spectrum'},
            'random': {k: v for k, v in bp_rand.items() if k != 'power_spectrum'},
            'no_gap': {k: v for k, v in bp_zero.items() if k != 'power_spectrum'},
            'evolved_spectrum': bp_evol['power_spectrum'],
            'random_spectrum': bp_rand['power_spectrum'],
            'freqs': bp_evol['freqs'],
        })
        print(f"  Seed {s}: evol mid={bp_evol['mid']:.4f} rand mid={bp_rand['mid']:.4f}", flush=True)

    with open(os.path.join(RESULTS_DIR, 'fft_analysis.json'), 'w') as f:
        json.dump(fft_results, f, indent=2)

    # Plot FFT spectra (seed 0)
    fig, ax = plt.subplots(figsize=(8, 4))
    freqs = np.array(fft_results[0]['freqs'])
    ps_evol = np.array(fft_results[0]['evolved_spectrum'])
    ps_rand = np.array(fft_results[0]['random_spectrum'])
    ps_evol_n = ps_evol / (ps_evol.sum() + 1e-12)
    ps_rand_n = ps_rand / (ps_rand.sum() + 1e-12)
    ax.semilogy(freqs[1:], ps_evol_n[1:], label='Evolved gap', color='steelblue')
    ax.semilogy(freqs[1:], ps_rand_n[1:], label='Random gap', color='tomato', alpha=0.7)
    ax.set_xlabel('Frequency (normalized)')
    ax.set_ylabel('Power spectral density')
    ax.set_title('FFT Power Spectrum: Evolved vs Random Gap Junctions')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fft_spectra.png'), dpi=150)
    plt.close()

    # ── Finding 4: Connectivity analysis ─────────────────────────────────────
    print("\n=== FINDING 4: Connectivity Analysis ===", flush=True)
    connectivity_results = []
    for s in range(N_SEEDS):
        genome = np.array(nback_no_bptt_results[s]['genome'])
        G_evol = genome_to_G(genome, N_HIDDEN, K_PAIRS, PAIR_IDX)
        st_evol = graph_stats(G_evol)
        st_er = random_er_graph_stats(N_HIDDEN, st_evol['n_edges'], st_evol['total_weight'], seed=s)
        print(f"  Seed {s}: evol Q={st_evol['modularity']:.4f} cc={st_evol['clustering_coeff']:.4f} | ER Q={st_er['modularity']:.4f} cc={st_er['clustering_coeff']:.4f}", flush=True)
        connectivity_results.append({'seed': s, 'evolved': st_evol, 'erdos_renyi': st_er})

    with open(os.path.join(RESULTS_DIR, 'connectivity_analysis.json'), 'w') as f:
        json.dump(connectivity_results, f, indent=2)

    # Plot heatmaps
    genome0 = np.array(nback_no_bptt_results[0]['genome'])
    G_evol0 = genome_to_G(genome0, N_HIDDEN, K_PAIRS, PAIR_IDX)
    G_rand0 = make_random_G(0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(G_evol0, cmap='hot', aspect='auto')
    axes[0].set_title('Evolved G_gap (seed 0)')
    plt.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(G_rand0, cmap='hot', aspect='auto')
    axes[1].set_title('Random G_gap (seed 0)')
    plt.colorbar(im1, ax=axes[1])
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'gap_heatmaps.png'), dpi=150)
    plt.close()

    # ── Finding 5: No-syn gap ─────────────────────────────────────────────────
    print("\n=== FINDING 5: Gap junctions without synaptic learning ===", flush=True)
    f5_results = []
    for s in range(N_SEEDS):
        genome = np.array(nback_no_bptt_results[s]['genome'])
        G_evol = genome_to_G(genome, N_HIDDEN, K_PAIRS, PAIR_IDX)
        G_zero = np.zeros((N_HIDDEN, N_HIDDEN))
        G_rand = make_random_G(s + 100)  # different random seed

        m_evol = make_model_with_G(G_evol, 'nback', s)
        m_zero = make_model_with_G(G_zero, 'nback', s)
        m_rand = make_model_with_G(G_rand, 'nback', s)

        acc_evol, _ = final_eval(m_evol, 'nback')
        acc_zero, _ = final_eval(m_zero, 'nback')
        acc_rand, _ = final_eval(m_rand, 'nback')

        print(f"  Seed {s}: evol={acc_evol:.4f} zero={acc_zero:.4f} rand={acc_rand:.4f}", flush=True)
        f5_results.append({
            'seed': s,
            'evolved_gap_no_syn': acc_evol,
            'no_gap_no_syn': acc_zero,
            'rand_gap_no_syn': acc_rand,
        })

    with open(os.path.join(RESULTS_DIR, 'finding5_nosyn.json'), 'w') as f:
        json.dump(f5_results, f, indent=2)

    # ── Aggregate + stats ─────────────────────────────────────────────────────
    print("\n=== Aggregating ===", flush=True)

    def ttest(a, b):
        t, p = stats.ttest_rel(np.array(a), np.array(b))
        return float(t), float(p)

    def sig(p):
        if p < 0.001: return '***'
        if p < 0.01:  return '**'
        if p < 0.05:  return '*'
        return 'n.s.'

    f1_no   = [r['no_gap'] for r in nback_no_bptt_results]
    f1_rand = [r['random_gap'] for r in nback_no_bptt_results]
    f1_uni  = [r['uniform_gap'] for r in nback_no_bptt_results]
    f1_evol = [r['evolved_gap'] for r in nback_no_bptt_results]
    t1, p1   = ttest(f1_evol, f1_no)
    t1r, p1r = ttest(f1_evol, f1_rand)

    f1b_no   = [r['no_gap'] for r in nback_bptt_results]
    f1b_rand = [r['random_gap'] for r in nback_bptt_results]
    f1b_evol = [r['evolved_gap'] for r in nback_bptt_results]
    t1b, p1b = ttest(f1b_evol, f1b_no)

    f2_no   = [r['no_gap'] for r in dmts_results]
    f2_rand = [r['random_gap'] for r in dmts_results]
    f2_evol = [r['evolved_gap'] for r in dmts_results]
    t2, p2  = ttest(f2_evol, f2_no)

    f3_evol_mid  = [r['evolved']['mid'] for r in fft_results]
    f3_rand_mid  = [r['random']['mid'] for r in fft_results]
    f3_evol_high = [r['evolved']['high'] for r in fft_results]
    f3_rand_high = [r['random']['high'] for r in fft_results]
    t3, p3 = ttest(f3_evol_mid, f3_rand_mid)

    f4_evol_q  = [r['evolved']['modularity'] for r in connectivity_results]
    f4_er_q    = [r['erdos_renyi']['modularity'] for r in connectivity_results]
    f4_evol_cc = [r['evolved']['clustering_coeff'] for r in connectivity_results]
    f4_er_cc   = [r['erdos_renyi']['clustering_coeff'] for r in connectivity_results]
    t4q, p4q   = ttest(f4_evol_q, f4_er_q)
    t4cc, p4cc = ttest(f4_evol_cc, f4_er_cc)

    f5_evol = [r['evolved_gap_no_syn'] for r in f5_results]
    f5_zero = [r['no_gap_no_syn'] for r in f5_results]
    f5_rand = [r['rand_gap_no_syn'] for r in f5_results]
    t5,  p5  = ttest(f5_evol, f5_zero)
    t5r, p5r = ttest(f5_evol, f5_rand)

    def mn(lst):
        return float(np.mean(lst))
    def sd(lst):
        return float(np.std(lst))

    master = {
        'finding1_nback_no_bptt': {
            'no_gap':      {'mean': mn(f1_no),   'std': sd(f1_no)},
            'random_gap':  {'mean': mn(f1_rand),  'std': sd(f1_rand)},
            'uniform_gap': {'mean': mn(f1_uni),   'std': sd(f1_uni)},
            'evolved_gap': {'mean': mn(f1_evol),  'std': sd(f1_evol)},
            't_evol_vs_no': t1, 'p_evol_vs_no': p1,
            't_evol_vs_rand': t1r, 'p_evol_vs_rand': p1r,
        },
        'finding1b_nback_bptt': {
            'no_gap':      {'mean': mn(f1b_no),   'std': sd(f1b_no)},
            'random_gap':  {'mean': mn(f1b_rand),  'std': sd(f1b_rand)},
            'evolved_gap': {'mean': mn(f1b_evol),  'std': sd(f1b_evol)},
            't_evol_vs_no': t1b, 'p_evol_vs_no': p1b,
        },
        'finding2_dmts': {
            'no_gap':      {'mean': mn(f2_no),   'std': sd(f2_no)},
            'random_gap':  {'mean': mn(f2_rand),  'std': sd(f2_rand)},
            'evolved_gap': {'mean': mn(f2_evol),  'std': sd(f2_evol)},
            't_evol_vs_no': t2, 'p_evol_vs_no': p2,
        },
        'finding3_fft': {
            'evolved_mid':  {'mean': mn(f3_evol_mid),  'std': sd(f3_evol_mid)},
            'random_mid':   {'mean': mn(f3_rand_mid),  'std': sd(f3_rand_mid)},
            'evolved_high': {'mean': mn(f3_evol_high), 'std': sd(f3_evol_high)},
            'random_high':  {'mean': mn(f3_rand_high), 'std': sd(f3_rand_high)},
            't_mid': t3, 'p_mid': p3,
        },
        'finding4_connectivity': {
            'evolved_modularity': {'mean': mn(f4_evol_q),  'std': sd(f4_evol_q)},
            'er_modularity':      {'mean': mn(f4_er_q),    'std': sd(f4_er_q)},
            'evolved_clustering': {'mean': mn(f4_evol_cc), 'std': sd(f4_evol_cc)},
            'er_clustering':      {'mean': mn(f4_er_cc),   'std': sd(f4_er_cc)},
            't_modularity': t4q, 'p_modularity': p4q,
            't_clustering': t4cc, 'p_clustering': p4cc,
        },
        'finding5_nosyn': {
            'evolved_gap': {'mean': mn(f5_evol), 'std': sd(f5_evol)},
            'no_gap':      {'mean': mn(f5_zero), 'std': sd(f5_zero)},
            'rand_gap':    {'mean': mn(f5_rand), 'std': sd(f5_rand)},
            't_evol_vs_no': t5, 'p_evol_vs_no': p5,
            't_evol_vs_rand': t5r, 'p_evol_vs_rand': p5r,
        },
        'config': {
            'n_hidden': N_HIDDEN, 'k_pairs': K_PAIRS, 'n_seeds': N_SEEDS,
            'popsize': POPSIZE, 'maxiter': MAXITER, 'maxiter_bptt': MAXITER_BPTT,
            'alpha': ALPHA, 'device': DEVICE, 'total_time_min': (time.time()-t_start)/60,
        }
    }

    with open(os.path.join(RESULTS_DIR, 'master_summary.json'), 'w') as f:
        json.dump(master, f, indent=2)

    # ── Figures ───────────────────────────────────────────────────────────────
    # Evolution curves
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in range(N_SEEDS):
        hist = nback_no_bptt_results[s]['fitness_history']
        ax.plot([-x for x in hist], alpha=0.6, label=f'Seed {s}')
    ax.set_xlabel('Generation')
    ax.set_ylabel('Best accuracy')
    ax.set_title('CMA-ES: N-back (no BPTT)')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'evolution_curves.png'), dpi=150)
    plt.close()

    # Accuracy bars
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    conds_nb = ['No gap', 'Random gap', 'Uniform gap', 'Evolved gap']
    ms_nb = [mn(f1_no), mn(f1_rand), mn(f1_uni), mn(f1_evol)]
    ss_nb = [sd(f1_no), sd(f1_rand), sd(f1_uni), sd(f1_evol)]
    axes[0].bar(conds_nb, ms_nb, yerr=ss_nb,
                color=['gray','tomato','goldenrod','steelblue'], capsize=5, edgecolor='black')
    axes[0].set_ylim(0, 1); axes[0].set_ylabel('Accuracy')
    axes[0].set_title('N-back (no BPTT)')
    axes[0].axhline(0.125, color='black', ls='--', alpha=0.5, label='Chance')
    axes[0].legend()

    conds_d = ['No gap', 'Random gap', 'Evolved gap']
    ms_d = [mn(f2_no), mn(f2_rand), mn(f2_evol)]
    ss_d = [sd(f2_no), sd(f2_rand), sd(f2_evol)]
    axes[1].bar(conds_d, ms_d, yerr=ss_d,
                color=['gray','tomato','steelblue'], capsize=5, edgecolor='black')
    axes[1].set_ylim(0, 1); axes[1].set_ylabel('Accuracy')
    axes[1].set_title('DMTS (with BPTT)')
    axes[1].axhline(0.5, color='black', ls='--', alpha=0.5, label='Chance')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'accuracy_bars.png'), dpi=150)
    plt.close()

    # ── RESULTS.md ────────────────────────────────────────────────────────────
    results_md = f"""# Gap Junction Evolution Experiment — Results

**Config**: N={N_HIDDEN} neurons, K={K_PAIRS} evolved pairs, {N_SEEDS} seeds
CMA-ES: {MAXITER} gens (no-BPTT) / {MAXITER_BPTT} gens (BPTT), popsize={POPSIZE}
BPTT: {BPTT_EPOCHS_INNER} inner epochs during evolution, {BPTT_EPOCHS_FINAL} final fine-tune
alpha={ALPHA}, device={DEVICE}
**Total runtime**: {(time.time()-t_start)/60:.1f} min

---

## Finding 1: N-back Accuracy (no BPTT)

Gap junctions alone evolved to maximize 2-back accuracy (W_syn random/fixed throughout).

| Condition     | Mean Acc | Std    |
|---------------|----------|--------|
| No gap        | {mn(f1_no):.4f}   | {sd(f1_no):.4f} |
| Random gap    | {mn(f1_rand):.4f}   | {sd(f1_rand):.4f} |
| Uniform gap   | {mn(f1_uni):.4f}   | {sd(f1_uni):.4f} |
| Evolved gap   | {mn(f1_evol):.4f}   | {sd(f1_evol):.4f} |

- Evolved vs no-gap: t={t1:.3f}, p={p1:.4f} {sig(p1)}
- Evolved vs random: t={t1r:.3f}, p={p1r:.4f} {sig(p1r)}

Evolved gap junctions {"outperform" if mn(f1_evol)>mn(f1_no) else "do not outperform"} no-gap by {abs(mn(f1_evol)-mn(f1_no)):.4f} acc pts.

---

## Finding 1b: N-back Accuracy (with BPTT)

| Condition          | Mean Acc | Std    |
|--------------------|----------|--------|
| No gap + BPTT      | {mn(f1b_no):.4f}   | {sd(f1b_no):.4f} |
| Random gap + BPTT  | {mn(f1b_rand):.4f}   | {sd(f1b_rand):.4f} |
| Evolved gap + BPTT | {mn(f1b_evol):.4f}   | {sd(f1b_evol):.4f} |

- Evolved+BPTT vs no-gap+BPTT: t={t1b:.3f}, p={p1b:.4f} {sig(p1b)}

Evolved gap {"further boosts" if mn(f1b_evol)>mn(f1b_no) else "does not further boost"} BPTT performance by {abs(mn(f1b_evol)-mn(f1b_no)):.4f} acc pts.

---

## Finding 2: DMTS Accuracy (with BPTT)

| Condition          | Mean Acc | Std    |
|--------------------|----------|--------|
| No gap + BPTT      | {mn(f2_no):.4f}   | {sd(f2_no):.4f} |
| Random gap + BPTT  | {mn(f2_rand):.4f}   | {sd(f2_rand):.4f} |
| Evolved gap + BPTT | {mn(f2_evol):.4f}   | {sd(f2_evol):.4f} |

- Evolved vs no-gap: t={t2:.3f}, p={p2:.4f} {sig(p2)}

Gap junctions {"significantly help DMTS" if p2<0.05 else "do not significantly help DMTS"} (+{abs(mn(f2_evol)-mn(f2_no)):.4f} acc pts vs no-gap).

---

## Finding 3: Oscillatory Power (FFT)

Hidden-state trajectories (T=200 steps) analyzed for frequency content.

| Condition  | Mid-band power | High-band power |
|------------|---------------|-----------------|
| Evolved    | {mn(f3_evol_mid):.4f} ± {sd(f3_evol_mid):.4f} | {mn(f3_evol_high):.4f} ± {sd(f3_evol_high):.4f} |
| Random gap | {mn(f3_rand_mid):.4f} ± {sd(f3_rand_mid):.4f} | {mn(f3_rand_high):.4f} ± {sd(f3_rand_high):.4f} |

- Mid-band t-test: t={t3:.3f}, p={p3:.4f} {sig(p3)}

Evolved gap junctions {"produce significantly more mid-freq power" if p3<0.05 else "do not produce significantly different mid-freq power"} ({mn(f3_evol_mid):.4f} vs {mn(f3_rand_mid):.4f}).

---

## Finding 4: Connectivity Structure

| Metric           | Evolved G_gap              | Erdos-Renyi baseline       |
|------------------|---------------------------|---------------------------|
| Modularity Q     | {mn(f4_evol_q):.4f} ± {sd(f4_evol_q):.4f} | {mn(f4_er_q):.4f} ± {sd(f4_er_q):.4f} |
| Clustering coeff | {mn(f4_evol_cc):.4f} ± {sd(f4_evol_cc):.4f} | {mn(f4_er_cc):.4f} ± {sd(f4_er_cc):.4f} |

- Modularity t-test: t={t4q:.3f}, p={p4q:.4f} {sig(p4q)}
- Clustering t-test: t={t4cc:.3f}, p={p4cc:.4f} {sig(p4cc)}

Evolved G_gap is {"significantly more modular" if p4q<0.05 else "not significantly more modular"} (Q: {mn(f4_evol_q):.4f} vs {mn(f4_er_q):.4f}) and {"more clustered" if mn(f4_evol_cc)>mn(f4_er_cc) else "less clustered"} (cc: {mn(f4_evol_cc):.4f} vs {mn(f4_er_cc):.4f}).

---

## Finding 5: Gap Junctions Without Synaptic Learning

| Condition             | Mean Acc | Std    |
|-----------------------|----------|--------|
| Evolved gap, random W | {mn(f5_evol):.4f}   | {sd(f5_evol):.4f} |
| No gap, random W      | {mn(f5_zero):.4f}   | {sd(f5_zero):.4f} |
| Random gap, random W  | {mn(f5_rand):.4f}   | {sd(f5_rand):.4f} |

- Evolved vs no-gap: t={t5:.3f}, p={p5:.4f} {sig(p5)}
- Evolved vs random gap: t={t5r:.3f}, p={p5r:.4f} {sig(p5r)}

Without learned synaptic weights, evolved gap junctions alone provide {abs(mn(f5_evol)-mn(f5_zero)):.4f} acc pts advantage ({sig(p5)}).

---

## Summary Table

| Finding | Result |
|---------|--------|
| 1. N-back (no BPTT) | Evol={mn(f1_evol):.3f} vs No-gap={mn(f1_no):.3f}, Δ={mn(f1_evol)-mn(f1_no):+.3f}, p={p1:.4f} {sig(p1)} |
| 1b. N-back (BPTT)   | Evol+BPTT={mn(f1b_evol):.3f} vs No-gap+BPTT={mn(f1b_no):.3f}, Δ={mn(f1b_evol)-mn(f1b_no):+.3f}, p={p1b:.4f} {sig(p1b)} |
| 2. DMTS              | Evol={mn(f2_evol):.3f} vs No-gap={mn(f2_no):.3f}, Δ={mn(f2_evol)-mn(f2_no):+.3f}, p={p2:.4f} {sig(p2)} |
| 3. FFT mid-power     | Evol={mn(f3_evol_mid):.3f} vs Rand={mn(f3_rand_mid):.3f}, p={p3:.4f} {sig(p3)} |
| 4. Modularity Q      | Evol Q={mn(f4_evol_q):.3f} vs ER Q={mn(f4_er_q):.3f}, p={p4q:.4f} {sig(p4q)} |
| 5. No-syn gap        | Evol gap={mn(f5_evol):.3f} vs No gap={mn(f5_zero):.3f}, Δ={mn(f5_evol)-mn(f5_zero):+.3f}, p={p5:.4f} {sig(p5)} |
"""

    with open(os.path.join(RESULTS_DIR, 'RESULTS.md'), 'w') as f:
        f.write(results_md)

    print("\n=== RESULTS.md written ===", flush=True)
    print(results_md, flush=True)
    print(f"\nAll done. Total time: {(time.time()-t_start)/60:.1f} min", flush=True)
