#!/usr/bin/env python3
"""
Expression-derived gap junction prototype.

This is intentionally small and NumPy-only.  A compact genome maps neuron
position to expression vectors; gap conductance is then derived from expression
compatibility and spatial distance.  The quick test is a delayed match-to-sample
(DMTS) reservoir readout: recurrent weights are fixed, each candidate G_gap is
fixed, and only a ridge readout is trained.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np


Array = np.ndarray


@dataclass
class Config:
    seed: int = 0
    n_neurons: int = 40
    stim_dim: int = 8
    delay: int = 8
    train_trials: int = 2048
    val_trials: int = 1024
    test_trials: int = 4096
    expression_candidates: int = 128
    direct_candidates: int = 128
    random_candidates: int = 20
    expression_dim: int = 4
    alpha: float = 0.35
    rec_radius: float = 0.4
    ridge_lambda: float = 1e-2


def sigmoid(x: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-x))


def make_dmts(rng: np.random.Generator, n_trials: int, stim_dim: int, delay: int) -> Tuple[Array, Array, Array]:
    """Categorical DMTS: sample class, blank delay, probe class + flag."""
    sample = rng.integers(0, stim_dim, size=n_trials)
    match = rng.random(n_trials) < 0.5
    probe = sample.copy()
    for idx in np.where(~match)[0]:
        probe[idx] = rng.choice([j for j in range(stim_dim) if j != sample[idx]])

    n_in = stim_dim * 2 + 1
    seq_len = delay + 2
    x = np.zeros((seq_len, n_trials, n_in), dtype=np.float32)
    x[0, np.arange(n_trials), sample] = 1.0
    x[-1, np.arange(n_trials), stim_dim + probe] = 1.0
    x[-1, :, 2 * stim_dim] = 1.0
    y = match.astype(np.float64) * 2.0 - 1.0
    return x, y, sample


def make_reservoir(rng: np.random.Generator, n_neurons: int, n_in: int, radius: float) -> Tuple[Array, Array, Array]:
    w_in = rng.normal(0.0, 1.0 / math.sqrt(n_in), size=(n_neurons, n_in)).astype(np.float32)
    w_rec = rng.normal(0.0, 1.0 / math.sqrt(n_neurons), size=(n_neurons, n_neurons)).astype(np.float32)
    spectral_radius = max(abs(np.linalg.eigvals(w_rec)))
    w_rec = (w_rec * (radius / spectral_radius)).astype(np.float32)
    bias = np.zeros(n_neurons, dtype=np.float32)
    return w_in, w_rec, bias


def position_features(n_neurons: int) -> Tuple[Array, Array, Array]:
    pos = np.linspace(0.0, 1.0, n_neurons, endpoint=False)
    theta = 2.0 * np.pi * pos
    features = np.stack(
        [
            np.ones(n_neurons),
            2.0 * pos - 1.0,
            np.sin(theta),
            np.cos(theta),
            np.sin(2.0 * theta),
            np.cos(2.0 * theta),
        ],
        axis=1,
    )
    dist = np.abs(pos[:, None] - pos[None, :])
    ring_dist = np.minimum(dist, 1.0 - dist)
    return pos, features.astype(np.float64), ring_dist.astype(np.float64)


def normalize_gap(gap: Array, target_mean_degree: float) -> Array:
    gap = (gap + gap.T) * 0.5
    np.fill_diagonal(gap, 0.0)
    mean_degree = gap.sum(axis=1).mean()
    if mean_degree > 1e-12:
        gap = gap * (target_mean_degree / mean_degree)
    return gap.astype(np.float32)


def expression_gap_from_genome(
    genome: Array,
    features: Array,
    distance: Array,
    expression_dim: int,
) -> Tuple[Array, Array, Dict[str, float]]:
    n_features = features.shape[1]
    w_size = n_features * expression_dim
    w = genome[:w_size].reshape(n_features, expression_dim)
    bias = genome[w_size : w_size + expression_dim]
    raw_threshold, raw_sharpness, raw_length, raw_degree = genome[w_size + expression_dim :]

    expression = np.tanh(features @ w + bias)
    normed = expression / (np.linalg.norm(expression, axis=1, keepdims=True) + 1e-8)
    compatibility = normed @ normed.T

    threshold = -0.2 + sigmoid(raw_threshold) * 1.0
    sharpness = 2.0 + sigmoid(raw_sharpness) * 12.0
    length_scale = 0.05 + sigmoid(raw_length) * 0.30
    target_degree = 0.05 + sigmoid(raw_degree) * 1.45

    compat_gate = sigmoid(sharpness * (compatibility - threshold))
    spatial_gate = np.exp(-((distance / length_scale) ** 2))
    gap = normalize_gap(compat_gate * spatial_gate, target_degree)

    params = {
        "threshold": float(threshold),
        "sharpness": float(sharpness),
        "length_scale": float(length_scale),
        "target_mean_degree": float(target_degree),
    }
    return gap, expression.astype(np.float32), params


def sample_expression_genome(rng: np.random.Generator, n_features: int, expression_dim: int) -> Array:
    n = n_features * expression_dim + expression_dim + 4
    genome = rng.normal(0.0, 1.0, size=n)
    genome[-4:] = rng.normal(0.0, 1.5, size=4)
    return genome.astype(np.float64)


def direct_gap_from_genome(genome: Array, n_neurons: int) -> Array:
    tri = np.triu_indices(n_neurons, 1)
    edge_count = len(tri[0])
    raw_edges = genome[:edge_count]
    target_degree = 0.05 + sigmoid(genome[-1]) * 1.45
    gap = np.zeros((n_neurons, n_neurons), dtype=np.float64)
    gap[tri] = sigmoid(raw_edges)
    gap = gap + gap.T
    return normalize_gap(gap, float(target_degree))


def sample_direct_genome(rng: np.random.Generator, n_neurons: int) -> Array:
    edge_count = n_neurons * (n_neurons - 1) // 2
    genes = rng.normal(-1.5, 1.2, size=edge_count + 1)
    return genes.astype(np.float64)


def random_gap(rng: np.random.Generator, n_neurons: int, edge_p: float = 0.15) -> Array:
    tri = np.triu_indices(n_neurons, 1)
    gap = np.zeros((n_neurons, n_neurons), dtype=np.float64)
    active = rng.random(len(tri[0])) < edge_p
    gap[tri] = rng.gamma(shape=1.2, scale=1.0, size=len(tri[0])) * active
    gap = gap + gap.T
    return normalize_gap(gap, target_mean_degree=0.5)


def run_reservoir(x: Array, gap: Array, reservoir: Tuple[Array, Array, Array], alpha: float) -> Array:
    w_in, w_rec, bias = reservoir
    h = np.zeros((x.shape[1], w_rec.shape[0]), dtype=np.float32)
    gap_t = gap.T.astype(np.float32)
    degree = gap.sum(axis=1).astype(np.float32)
    for t in range(x.shape[0]):
        gap_current = h @ gap_t - h * degree
        pre = x[t] @ w_in.T + h @ w_rec.T + gap_current + bias
        h = (1.0 - alpha) * h + alpha * np.tanh(pre).astype(np.float32)
    return h.astype(np.float64)


def ridge_fit(hidden: Array, y: Array, ridge_lambda: float) -> Array:
    x = np.column_stack([hidden, np.ones(hidden.shape[0])])
    reg = ridge_lambda * np.eye(x.shape[1])
    reg[-1, -1] = 0.0
    return np.linalg.solve(x.T @ x + reg, x.T @ y)


def ridge_predict(weights: Array, hidden: Array) -> Array:
    x = np.column_stack([hidden, np.ones(hidden.shape[0])])
    return x @ weights


def binary_accuracy(scores: Array, y: Array) -> float:
    return float(((scores > 0.0) == (y > 0.0)).mean())


def multiclass_ridge_accuracy(hidden_train: Array, labels_train: Array, hidden_test: Array, labels_test: Array, n_classes: int) -> float:
    y = np.eye(n_classes, dtype=np.float64)[labels_train]
    x_train = np.column_stack([hidden_train, np.ones(hidden_train.shape[0])])
    x_test = np.column_stack([hidden_test, np.ones(hidden_test.shape[0])])
    reg = 1e-2 * np.eye(x_train.shape[1])
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(x_train.T @ x_train + reg, x_train.T @ y)
    pred = np.argmax(x_test @ weights, axis=1)
    return float((pred == labels_test).mean())


def evaluate_gap(
    gap: Array,
    data: Dict[str, Tuple[Array, Array, Array]],
    reservoir: Tuple[Array, Array, Array],
    cfg: Config,
) -> Dict[str, float]:
    h_train = run_reservoir(data["train"][0], gap, reservoir, cfg.alpha)
    readout = ridge_fit(h_train, data["train"][1], cfg.ridge_lambda)
    h_val = run_reservoir(data["val"][0], gap, reservoir, cfg.alpha)
    h_test = run_reservoir(data["test"][0], gap, reservoir, cfg.alpha)
    return {
        "val_accuracy": binary_accuracy(ridge_predict(readout, h_val), data["val"][1]),
        "test_accuracy": binary_accuracy(ridge_predict(readout, h_test), data["test"][1]),
        "sample_memory_accuracy": multiclass_ridge_accuracy(
            h_train,
            data["train"][2],
            h_test,
            data["test"][2],
            cfg.stim_dim,
        ),
        "state_variance": float(np.var(h_test)),
        "mean_abs_state": float(np.mean(np.abs(h_test))),
    }


def gap_metrics(gap: Array, distance: Array, expression: Array | None = None) -> Dict[str, float]:
    n = gap.shape[0]
    tri = np.triu_indices(n, 1)
    weights = gap[tri]
    active = weights > 1e-5
    degree = gap.sum(axis=1)
    metrics = {
        "gene_edges": int(len(weights)),
        "active_edges": int(active.sum()),
        "weighted_density": float(active.mean()),
        "mean_degree": float(degree.mean()),
        "max_degree": float(degree.max()),
        "degree_cv": float(degree.std() / (degree.mean() + 1e-12)),
        "mean_edge_weight": float(weights[active].mean()) if active.any() else 0.0,
        "weighted_mean_distance": 0.0,
    }
    if weights.sum() > 1e-12:
        metrics["weighted_mean_distance"] = float((weights * distance[tri]).sum() / weights.sum())
    if expression is not None and weights.sum() > 1e-12:
        normed = expression / (np.linalg.norm(expression, axis=1, keepdims=True) + 1e-8)
        compat = normed @ normed.T
        metrics["weighted_expression_compatibility"] = float((weights * compat[tri]).sum() / weights.sum())
    return metrics


def summarize_scores(scores: Iterable[float]) -> Dict[str, float]:
    values = np.array(list(scores), dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "best": float(values.max()),
        "worst": float(values.min()),
    }


def search_expression(
    cfg: Config,
    data: Dict[str, Tuple[Array, Array, Array]],
    reservoir: Tuple[Array, Array, Array],
    features: Array,
    distance: Array,
) -> Dict[str, object]:
    rng = np.random.default_rng(cfg.seed + 1000)
    best: Dict[str, object] | None = None
    test_scores: List[float] = []
    for idx in range(cfg.expression_candidates):
        genome = sample_expression_genome(rng, features.shape[1], cfg.expression_dim)
        gap, expression, params = expression_gap_from_genome(genome, features, distance, cfg.expression_dim)
        evals = evaluate_gap(gap, data, reservoir, cfg)
        test_scores.append(evals["test_accuracy"])
        if best is None or evals["val_accuracy"] > best["eval"]["val_accuracy"]:
            best = {
                "candidate": idx,
                "genome": genome,
                "gap": gap,
                "expression": expression,
                "params": params,
                "eval": evals,
            }
    assert best is not None
    best["search_test_accuracy_summary"] = summarize_scores(test_scores)
    return best


def search_direct(
    cfg: Config,
    data: Dict[str, Tuple[Array, Array, Array]],
    reservoir: Tuple[Array, Array, Array],
) -> Dict[str, object]:
    rng = np.random.default_rng(cfg.seed + 2000)
    best: Dict[str, object] | None = None
    test_scores: List[float] = []
    for idx in range(cfg.direct_candidates):
        genome = sample_direct_genome(rng, cfg.n_neurons)
        gap = direct_gap_from_genome(genome, cfg.n_neurons)
        evals = evaluate_gap(gap, data, reservoir, cfg)
        test_scores.append(evals["test_accuracy"])
        if best is None or evals["val_accuracy"] > best["eval"]["val_accuracy"]:
            best = {
                "candidate": idx,
                "genome": genome,
                "gap": gap,
                "eval": evals,
            }
    assert best is not None
    best["search_test_accuracy_summary"] = summarize_scores(test_scores)
    return best


def evaluate_random_baseline(
    cfg: Config,
    data: Dict[str, Tuple[Array, Array, Array]],
    reservoir: Tuple[Array, Array, Array],
    distance: Array,
) -> Dict[str, object]:
    rng = np.random.default_rng(cfg.seed + 3000)
    rows = []
    best = None
    for idx in range(cfg.random_candidates):
        gap = random_gap(rng, cfg.n_neurons)
        evals = evaluate_gap(gap, data, reservoir, cfg)
        row = {"candidate": idx, "gap": gap, "eval": evals}
        rows.append(row)
        if best is None or evals["val_accuracy"] > best["eval"]["val_accuracy"]:
            best = row
    assert best is not None
    return {
        "mean_eval": summarize_scores(row["eval"]["test_accuracy"] for row in rows),
        "best_eval": best["eval"],
        "best_metrics": gap_metrics(best["gap"], distance),
    }


def to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {
            k: to_jsonable(v)
            for k, v in value.items()
            if not (k == "gap" or (k == "expression" and isinstance(v, np.ndarray)))
        }
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    return value


def write_markdown(path: str, result: Dict[str, object]) -> None:
    cfg = result["config"]
    rows = result["conditions"]
    expr = rows["expression_search"]
    direct = rows["direct_search"]
    no_gap = rows["no_gap"]
    random = rows["random_gap"]
    lines = [
        "# Expression-Derived Gap Junction Prototype",
        "",
        "Compact expression genomes map position features to per-neuron expression vectors.",
        "Gap conductance is computed from expression compatibility times spatial decay, then",
        "tested in a fixed NumPy reservoir on a categorical DMTS readout.",
        "",
        "## Configuration",
        "",
        f"- Neurons: {cfg['n_neurons']}",
        f"- DMTS: stim_dim={cfg['stim_dim']}, delay={cfg['delay']}, train/val/test="
        f"{cfg['train_trials']}/{cfg['val_trials']}/{cfg['test_trials']}",
        f"- Search: expression={cfg['expression_candidates']}, direct={cfg['direct_candidates']}, "
        f"random={cfg['random_candidates']}",
        f"- Expression genes: {result['gene_counts']['expression']}",
        f"- Direct edge genes: {result['gene_counts']['direct']}",
        f"- Runtime seconds: {result['runtime_seconds']:.3f}",
        "",
        "## DMTS Readout Results",
        "",
        "| Condition | Validation accuracy | Test accuracy | Sample-memory accuracy |",
        "|---|---:|---:|---:|",
        f"| No gap | {no_gap['val_accuracy']:.4f} | {no_gap['test_accuracy']:.4f} | {no_gap['sample_memory_accuracy']:.4f} |",
        f"| Random gap mean | n/a | {random['mean_eval']['mean']:.4f} +/- {random['mean_eval']['std']:.4f} | n/a |",
        f"| Random gap best | {random['best_eval']['val_accuracy']:.4f} | {random['best_eval']['test_accuracy']:.4f} | {random['best_eval']['sample_memory_accuracy']:.4f} |",
        f"| Expression search best | {expr['eval']['val_accuracy']:.4f} | {expr['eval']['test_accuracy']:.4f} | {expr['eval']['sample_memory_accuracy']:.4f} |",
        f"| Direct-edge search best | {direct['eval']['val_accuracy']:.4f} | {direct['eval']['test_accuracy']:.4f} | {direct['eval']['sample_memory_accuracy']:.4f} |",
        "",
        "## Selected Topology",
        "",
        "| Metric | Expression | Direct | Random best |",
        "|---|---:|---:|---:|",
    ]
    for key in [
        "active_edges",
        "weighted_density",
        "mean_degree",
        "max_degree",
        "degree_cv",
        "weighted_mean_distance",
    ]:
        lines.append(
            f"| {key} | {expr['metrics'][key]:.4f} | {direct['metrics'][key]:.4f} | "
            f"{random['best_metrics'][key]:.4f} |"
        )
    lines += [
        "",
        "## Expression Parameters",
        "",
    ]
    for key, value in expr["params"].items():
        lines.append(f"- {key}: {value:.4f}")
    lines.append(f"- weighted_expression_compatibility: {expr['metrics']['weighted_expression_compatibility']:.4f}")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run(cfg: Config, output_dir: str) -> Dict[str, object]:
    start = time.time()
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    _, features, distance = position_features(cfg.n_neurons)
    n_in = cfg.stim_dim * 2 + 1
    reservoir = make_reservoir(rng, cfg.n_neurons, n_in, cfg.rec_radius)
    data = {
        "train": make_dmts(np.random.default_rng(cfg.seed + 11), cfg.train_trials, cfg.stim_dim, cfg.delay),
        "val": make_dmts(np.random.default_rng(cfg.seed + 12), cfg.val_trials, cfg.stim_dim, cfg.delay),
        "test": make_dmts(np.random.default_rng(cfg.seed + 13), cfg.test_trials, cfg.stim_dim, cfg.delay),
    }

    no_gap = np.zeros((cfg.n_neurons, cfg.n_neurons), dtype=np.float32)
    no_gap_eval = evaluate_gap(no_gap, data, reservoir, cfg)
    random_eval = evaluate_random_baseline(cfg, data, reservoir, distance)
    expression_best = search_expression(cfg, data, reservoir, features, distance)
    direct_best = search_direct(cfg, data, reservoir)

    expression_gene_count = features.shape[1] * cfg.expression_dim + cfg.expression_dim + 4
    direct_gene_count = cfg.n_neurons * (cfg.n_neurons - 1) // 2 + 1
    result = {
        "config": asdict(cfg),
        "gene_counts": {
            "expression": expression_gene_count,
            "direct": direct_gene_count,
            "compression_vs_direct": float(direct_gene_count / expression_gene_count),
        },
        "conditions": {
            "no_gap": no_gap_eval,
            "random_gap": random_eval,
            "expression_search": {
                "candidate": expression_best["candidate"],
                "genome": expression_best["genome"],
                "eval": expression_best["eval"],
                "params": expression_best["params"],
                "metrics": gap_metrics(
                    expression_best["gap"],
                    distance,
                    expression_best["expression"],
                ),
                "search_test_accuracy_summary": expression_best["search_test_accuracy_summary"],
            },
            "direct_search": {
                "candidate": direct_best["candidate"],
                "genome": direct_best["genome"],
                "eval": direct_best["eval"],
                "metrics": gap_metrics(direct_best["gap"], distance),
                "search_test_accuracy_summary": direct_best["search_test_accuracy_summary"],
            },
        },
        "runtime_seconds": float(time.time() - start),
    }

    json_path = os.path.join(output_dir, "expression_gap_results.json")
    md_path = os.path.join(output_dir, "RESULTS.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(result), f, indent=2)
    write_markdown(md_path, to_jsonable(result))
    return to_jsonable(result)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=os.path.join(os.path.dirname(__file__), "results"))
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--n-neurons", type=int, default=Config.n_neurons)
    parser.add_argument("--stim-dim", type=int, default=Config.stim_dim)
    parser.add_argument("--delay", type=int, default=Config.delay)
    parser.add_argument("--expression-candidates", type=int, default=Config.expression_candidates)
    parser.add_argument("--direct-candidates", type=int, default=Config.direct_candidates)
    parser.add_argument("--random-candidates", type=int, default=Config.random_candidates)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        seed=args.seed,
        n_neurons=args.n_neurons,
        stim_dim=args.stim_dim,
        delay=args.delay,
        expression_candidates=args.expression_candidates,
        direct_candidates=args.direct_candidates,
        random_candidates=args.random_candidates,
    )
    result = run(cfg, args.output_dir)
    conditions = result["conditions"]
    print(f"wrote {os.path.join(args.output_dir, 'expression_gap_results.json')}")
    print(f"runtime_seconds={result['runtime_seconds']:.3f}")
    print(
        "test_accuracy "
        f"no_gap={conditions['no_gap']['test_accuracy']:.4f} "
        f"random_best={conditions['random_gap']['best_eval']['test_accuracy']:.4f} "
        f"expression={conditions['expression_search']['eval']['test_accuracy']:.4f} "
        f"direct={conditions['direct_search']['eval']['test_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
