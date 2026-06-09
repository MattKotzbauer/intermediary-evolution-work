import numpy as np
import cma
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from rnn_gap import GapRNN


def genome_to_G(genome, n_hidden, K_pairs, pair_idx):
    """Decode genome to symmetric gap junction matrix."""
    conductances = np.abs(genome)  # ensure non-negative
    G = np.zeros((n_hidden, n_hidden))
    for k, (i, j) in enumerate(pair_idx):
        if k < len(conductances):
            G[i, j] = conductances[k]
            G[j, i] = conductances[k]
    return G


def evaluate_genome(genome, pair_idx, n_hidden, task='nback', n_eval=10, device='cpu',
                    use_bptt=False, bptt_epochs=20, alpha=0.3, n_in=None, n_back=2,
                    dmts_delay=8):
    """Evaluate a single genome. Returns negative accuracy (for minimization)."""
    from tasks import nback_batch, dmts_batch

    G = genome_to_G(genome, n_hidden, len(pair_idx), pair_idx)

    if n_in is None:
        n_in = 8 if task == 'nback' else 9  # 9 for dmts (8 stim + probe flag)

    model = GapRNN(
        n_in=n_in,
        n_hidden=n_hidden,
        n_out=1,
        alpha=alpha,
    ).to(device)
    model.set_gap(G)

    if use_bptt:
        optimizer = torch.optim.Adam(
            [model.W_syn, model.W_in, model.W_out, model.b], lr=1e-2
        )
        criterion = torch.nn.BCEWithLogitsLoss()
        for _ in range(bptt_epochs):
            if task == 'nback':
                x, y, nb = nback_batch(n_back=n_back, seq_len=40, batch=32, n_items=8)
            else:
                x, y, mask = dmts_batch(delay=dmts_delay, batch=32)
            x, y = x.to(device), y.to(device)
            out, _ = model(x)
            if task == 'nback':
                loss = criterion(out[n_back:], y[n_back:])
            else:
                mask = mask.to(device)
                loss = criterion(out * mask, y * mask)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([model.W_syn, model.W_in, model.W_out, model.b], 1.0)
            optimizer.step()

    # Evaluate
    accs = []
    with torch.no_grad():
        for _ in range(n_eval):
            if task == 'nback':
                x, y, nb = nback_batch(n_back=n_back, seq_len=50, batch=64, n_items=8)
                x, y = x.to(device), y.to(device)
                out, _ = model(x)
                preds = (torch.sigmoid(out[nb:]) > 0.5).float()
                acc = (preds == y[nb:]).float().mean().item()
            else:
                x, y, mask = dmts_batch(delay=dmts_delay, batch=64)
                x, y, mask = x.to(device), y.to(device), mask.to(device)
                out, _ = model(x)
                preds = (torch.sigmoid(out[-1:]) > 0.5).float()
                acc = (preds == y[-1:]).float().mean().item()
            accs.append(acc)
    return -np.mean(accs)  # negative for minimization


def run_cmaes(pair_idx, n_hidden, task='nback', sigma0=0.3, popsize=20, maxiter=200,
              device='cpu', seed=0, use_bptt=False, bptt_epochs=20, alpha=0.3,
              n_back=2, dmts_delay=8, verbose=True):
    """Run CMA-ES evolution. Returns best genome, best fitness, fitness history."""
    np.random.seed(seed)
    K_pairs = len(pair_idx)
    x0 = np.random.randn(K_pairs) * 0.1

    opts = cma.CMAOptions()
    opts['seed'] = seed
    opts['popsize'] = popsize
    opts['maxiter'] = maxiter
    opts['verbose'] = -9  # suppress CMA output
    opts['tolx'] = 1e-8
    opts['tolfun'] = 1e-8

    es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
    fitness_history = []
    best_fitness = float('inf')
    best_genome = x0.copy()

    gen = 0
    while not es.stop():
        solutions = es.ask()
        fitnesses = [
            evaluate_genome(
                g, pair_idx, n_hidden, task=task, n_eval=5, device=device,
                use_bptt=use_bptt, bptt_epochs=bptt_epochs, alpha=alpha,
                n_back=n_back, dmts_delay=dmts_delay
            )
            for g in solutions
        ]
        es.tell(solutions, fitnesses)
        best_gen = min(fitnesses)
        fitness_history.append(best_gen)
        if best_gen < best_fitness:
            best_fitness = best_gen
            best_genome = solutions[np.argmin(fitnesses)].copy()
        if verbose and gen % 20 == 0:
            print(f"  Gen {gen:3d}: best_acc={-best_fitness:.4f}", flush=True)
        gen += 1

    if verbose:
        print(f"  Final gen {gen}: best_acc={-best_fitness:.4f}", flush=True)

    return best_genome, best_fitness, fitness_history
