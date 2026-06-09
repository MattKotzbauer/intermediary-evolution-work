#!/usr/bin/env python3
"""
Expression-derived edge eligibility/contact prototype.

The developmental path is:

    position -> expression -> receptor, ligand, soft type, radius/locality
    -> directed contact score
    -> hard top-k contacts per cell
    -> symmetric normalized electrical conductance matrix

The task is a small delayed match-to-sample reservoir readout. Recurrent and
input weights are fixed per seed; only a linear ridge readout is fit. Candidate
gap matrices are selected by validation accuracy and compared with matched
top-k baselines.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


Array = np.ndarray
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class Config:
    n_neurons: int = 48
    n_classes: int = 6
    delay_steps: int = 14
    train_trials: int = 640
    val_trials: int = 320
    test_trials: int = 1280
    seeds: tuple[int, ...] = (0, 1, 2, 3)
    topk: int = 4
    expression_dim: int = 10
    receptor_dim: int = 5
    type_dim: int = 4
    cppn_hidden: int = 12
    expression_candidates: int = 96
    cppn_candidates: int = 96
    direct_candidates: int = 96
    random_candidates: int = 32
    target_total_conductance: float = 24.0
    gap_gain: float = 0.72
    leak: float = 0.38
    recurrent_radius: float = 0.64
    input_noise: float = 0.02
    distractor_prob: float = 0.62
    sample_scale: float = 1.15
    probe_scale: float = 0.95
    query_scale: float = 0.22
    ridge_l2: float = 0.03


def sigmoid(x: Array | float) -> Array | float:
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: Array, axis: int = -1) -> Array:
    z = x - np.max(x, axis=axis, keepdims=True)
    ez = np.exp(z)
    return ez / (np.sum(ez, axis=axis, keepdims=True) + 1e-12)


def spectral_radius(matrix: Array) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def make_positions(n: int) -> Array:
    cols = int(math.ceil(math.sqrt(n * 4.0 / 3.0)))
    rows = int(math.ceil(n / cols))
    yy, xx = np.mgrid[0:rows, 0:cols]
    pos = np.column_stack(
        [
            xx.ravel()[:n] / max(cols - 1, 1),
            yy.ravel()[:n] / max(rows - 1, 1),
        ]
    )
    return pos.astype(np.float64)


def position_features(pos: Array) -> Array:
    x = pos[:, 0]
    y = pos[:, 1]
    return np.column_stack(
        [
            np.ones(pos.shape[0]),
            x,
            y,
            x * y,
            x * x,
            y * y,
            np.sin(2.0 * np.pi * x),
            np.cos(2.0 * np.pi * x),
            np.sin(2.0 * np.pi * y),
            np.cos(2.0 * np.pi * y),
        ]
    ).astype(np.float64)


def pair_distance(pos: Array) -> Array:
    delta = pos[:, None, :] - pos[None, :, :]
    return (np.linalg.norm(delta, axis=-1) / math.sqrt(2.0)).astype(np.float64)


def topk_symmetric_gap(score: Array, weight: Array, topk: int, target_total: float) -> tuple[Array, Array]:
    n = score.shape[0]
    directed_score = score.copy()
    np.fill_diagonal(directed_score, -np.inf)
    chosen = np.zeros((n, n), dtype=bool)
    idx = np.argpartition(-directed_score, kth=topk - 1, axis=1)[:, :topk]
    chosen[np.arange(n)[:, None], idx] = True
    np.fill_diagonal(chosen, False)

    directed = np.where(chosen, np.maximum(weight, 0.0), 0.0)
    gap = np.maximum(directed, directed.T)
    np.fill_diagonal(gap, 0.0)
    upper_sum = float(np.sum(np.triu(gap, 1)))
    if upper_sum > 1e-12:
        gap *= target_total / upper_sum
    return gap.astype(np.float32), chosen


def expression_gene_count(cfg: Config, n_features: int) -> int:
    return (
        n_features * cfg.expression_dim
        + cfg.expression_dim
        + cfg.expression_dim * cfg.receptor_dim
        + cfg.receptor_dim
        + cfg.expression_dim * cfg.receptor_dim
        + cfg.receptor_dim
        + cfg.expression_dim * cfg.type_dim
        + cfg.type_dim
        + cfg.expression_dim
        + 1
        + 3
    )


def sample_expression_genome(rng: np.random.Generator, cfg: Config, n_features: int) -> Array:
    genome = rng.normal(0.0, 0.75, size=expression_gene_count(cfg, n_features))
    genome[-3:] = rng.normal(0.0, 1.25, size=3)
    return genome.astype(np.float64)


def expression_contact_gap(
    genome: Array,
    features: Array,
    distance: Array,
    cfg: Config,
) -> dict[str, Any]:
    cursor = 0
    n_features = features.shape[1]

    def take(size: int) -> Array:
        nonlocal cursor
        out = genome[cursor : cursor + size]
        cursor += size
        return out

    w_expr = take(n_features * cfg.expression_dim).reshape(n_features, cfg.expression_dim)
    b_expr = take(cfg.expression_dim)
    expression = np.tanh(features @ w_expr + b_expr)

    w_r = take(cfg.expression_dim * cfg.receptor_dim).reshape(cfg.expression_dim, cfg.receptor_dim)
    b_r = take(cfg.receptor_dim)
    w_l = take(cfg.expression_dim * cfg.receptor_dim).reshape(cfg.expression_dim, cfg.receptor_dim)
    b_l = take(cfg.receptor_dim)
    w_t = take(cfg.expression_dim * cfg.type_dim).reshape(cfg.expression_dim, cfg.type_dim)
    b_t = take(cfg.type_dim)
    w_radius = take(cfg.expression_dim)
    b_radius = float(take(1)[0])
    raw_beta, raw_type_gain, raw_weight_gain = take(3)

    receptor = sigmoid(expression @ w_r + b_r)
    ligand = sigmoid(expression @ w_l + b_l)
    receptor /= np.linalg.norm(receptor, axis=1, keepdims=True) + 1e-9
    ligand /= np.linalg.norm(ligand, axis=1, keepdims=True) + 1e-9
    soft_type = softmax(expression @ w_t + b_t, axis=1)
    radius = 0.06 + 0.38 * sigmoid(expression @ w_radius + b_radius)

    rl = receptor @ ligand.T
    # Receptor-ligand contact can be directional before hard top-k selection.
    type_compat = soft_type @ soft_type.T
    local_scale = np.sqrt(np.outer(radius, radius)) + 1e-6
    beta = 0.5 + 4.0 * float(sigmoid(raw_beta))
    type_gain = 0.15 + 1.35 * float(sigmoid(raw_type_gain))
    weight_gain = 0.5 + 3.0 * float(sigmoid(raw_weight_gain))
    locality = np.exp(-((distance / local_scale) ** 2))
    score = rl + type_gain * type_compat - beta * distance / local_scale
    weight = np.log1p(np.exp(weight_gain * (rl + type_compat))) * locality
    gap, directed = topk_symmetric_gap(score, weight, cfg.topk, cfg.target_total_conductance)

    return {
        "gap": gap,
        "directed": directed,
        "expression": expression,
        "receptor": receptor,
        "ligand": ligand,
        "soft_type": soft_type,
        "radius": radius,
        "params": {
            "beta_distance": beta,
            "type_gain": type_gain,
            "weight_gain": weight_gain,
            "mean_radius": float(np.mean(radius)),
            "std_radius": float(np.std(radius)),
        },
    }


def random_topk_gap(rng: np.random.Generator, distance: Array, cfg: Config) -> dict[str, Any]:
    score = rng.normal(0.0, 1.0, size=distance.shape)
    score = (score + 0.2 * score.T) / 1.2
    weight = rng.gamma(shape=1.4, scale=1.0, size=distance.shape)
    gap, directed = topk_symmetric_gap(score, weight, cfg.topk, cfg.target_total_conductance)
    return {"gap": gap, "directed": directed}


def radius_only_gap(distance: Array, cfg: Config, scale: float = 0.22) -> dict[str, Any]:
    score = -distance
    weight = np.exp(-((distance / scale) ** 2))
    gap, directed = topk_symmetric_gap(score, weight, cfg.topk, cfg.target_total_conductance)
    return {"gap": gap, "directed": directed, "params": {"scale": scale}}


def cppn_gene_count(cfg: Config) -> int:
    pair_features = 11
    return pair_features * cfg.cppn_hidden + cfg.cppn_hidden + cfg.cppn_hidden * 2 + 2


def sample_cppn_genome(rng: np.random.Generator, cfg: Config) -> Array:
    return rng.normal(0.0, 0.85, size=cppn_gene_count(cfg)).astype(np.float64)


def pair_features(pos: Array, distance: Array) -> Array:
    xi = pos[:, 0][:, None]
    yi = pos[:, 1][:, None]
    xj = pos[:, 0][None, :]
    yj = pos[:, 1][None, :]
    dx = xj - xi
    dy = yj - yi
    return np.stack(
        [
            np.ones_like(distance),
            xi + np.zeros_like(distance),
            yi + np.zeros_like(distance),
            xj + np.zeros_like(distance),
            yj + np.zeros_like(distance),
            dx,
            dy,
            np.abs(dx),
            np.abs(dy),
            distance,
            np.sin(2.0 * np.pi * distance),
        ],
        axis=-1,
    )


def cppn_gap(genome: Array, pos: Array, distance: Array, cfg: Config) -> dict[str, Any]:
    feats = pair_features(pos, distance)
    fdim = feats.shape[-1]
    cursor = 0
    w1 = genome[cursor : cursor + fdim * cfg.cppn_hidden].reshape(fdim, cfg.cppn_hidden)
    cursor += fdim * cfg.cppn_hidden
    b1 = genome[cursor : cursor + cfg.cppn_hidden]
    cursor += cfg.cppn_hidden
    w2 = genome[cursor : cursor + cfg.cppn_hidden * 2].reshape(cfg.cppn_hidden, 2)
    cursor += cfg.cppn_hidden * 2
    b2 = genome[cursor : cursor + 2]
    hidden = np.tanh(np.einsum("ijf,fh->ijh", feats, w1, optimize=True) + b1)
    out = hidden @ w2 + b2
    score = out[:, :, 0] - 1.4 * distance
    weight = np.log1p(np.exp(out[:, :, 1])) * np.exp(-((distance / 0.42) ** 2))
    gap, directed = topk_symmetric_gap(score, weight, cfg.topk, cfg.target_total_conductance)
    return {"gap": gap, "directed": directed}


def direct_gene_count(n: int) -> int:
    return n * (n - 1)


def sample_direct_genome(rng: np.random.Generator, n: int) -> Array:
    return rng.normal(0.0, 1.0, size=direct_gene_count(n)).astype(np.float64)


def direct_gap(genome: Array, n: int, cfg: Config) -> dict[str, Any]:
    tri = np.triu_indices(n, 1)
    edge_count = len(tri[0])
    score = np.full((n, n), -np.inf, dtype=np.float64)
    weight = np.zeros((n, n), dtype=np.float64)
    score_vals = genome[:edge_count]
    weight_vals = np.log1p(np.exp(genome[edge_count:]))
    score[tri] = score_vals
    score[(tri[1], tri[0])] = score_vals
    weight[tri] = weight_vals
    weight[(tri[1], tri[0])] = weight_vals
    gap, directed = topk_symmetric_gap(score, weight, cfg.topk, cfg.target_total_conductance)
    return {"gap": gap, "directed": directed}


def make_reservoir(seed: int, pos: Array, distance: Array, cfg: Config) -> dict[str, Array]:
    rng = np.random.default_rng(seed + 10_000)
    n = cfg.n_neurons
    local = np.exp(-((distance / 0.34) ** 2))
    w_rec = rng.normal(0.0, 1.0, size=(n, n)) * local
    np.fill_diagonal(w_rec, 0.0)
    w_rec *= cfg.recurrent_radius / max(spectral_radius(w_rec), 1e-9)

    n_inputs = 2 * cfg.n_classes + 1
    w_in = rng.normal(0.0, 0.10, size=(n, n_inputs))
    for cls in range(cfg.n_classes):
        x0 = (cls + 0.5) / cfg.n_classes
        sample_band = np.exp(-(((pos[:, 0] - x0) / 0.16) ** 2 + ((pos[:, 1] - 0.20) / 0.30) ** 2))
        probe_band = np.exp(-(((pos[:, 0] - x0) / 0.18) ** 2 + ((pos[:, 1] - 0.78) / 0.30) ** 2))
        w_in[:, cls] += cfg.sample_scale * sample_band
        w_in[:, cfg.n_classes + cls] += cfg.probe_scale * probe_band
    w_in[:, -1] += cfg.query_scale * rng.normal(0.0, 1.0, size=n)
    bias = rng.normal(0.0, 0.025, size=n)
    return {
        "w_rec": w_rec.astype(np.float32),
        "w_in": w_in.astype(np.float32),
        "bias": bias.astype(np.float32),
    }


def make_dmts(seed: int, n_trials: int, cfg: Config) -> tuple[Array, Array, Array]:
    rng = np.random.default_rng(seed)
    k = cfg.n_classes
    t_steps = cfg.delay_steps + 2
    n_inputs = 2 * k + 1
    sample = rng.integers(0, k, size=n_trials)
    match = rng.random(n_trials) < 0.5
    probe = sample.copy()
    mismatch_idx = np.flatnonzero(~match)
    if mismatch_idx.size:
        offsets = rng.integers(1, k, size=mismatch_idx.size)
        probe[mismatch_idx] = (sample[mismatch_idx] + offsets) % k

    x = rng.normal(0.0, cfg.input_noise, size=(t_steps, n_trials, n_inputs)).astype(np.float32)
    x[0, np.arange(n_trials), sample] += 1.0
    for t in range(1, cfg.delay_steps + 1):
        active = rng.random(n_trials) < cfg.distractor_prob
        distractor = rng.integers(0, k, size=n_trials)
        x[t, np.arange(n_trials)[active], k + distractor[active]] += 1.0
    x[-1, np.arange(n_trials), k + probe] += 1.0
    x[-1, :, -1] += 1.0
    y = match.astype(np.float64) * 2.0 - 1.0
    return x, y, sample.astype(np.int64)


def run_reservoir(inputs: Array, gap: Array, reservoir: dict[str, Array], cfg: Config) -> dict[str, Array]:
    w_rec = reservoir["w_rec"]
    w_in = reservoir["w_in"]
    bias = reservoir["bias"]
    batch = inputs.shape[1]
    n = w_rec.shape[0]
    h = np.zeros((batch, n), dtype=np.float32)
    degree = gap.sum(axis=1).astype(np.float32)
    gap_t = gap.T.astype(np.float32)
    states = np.zeros((inputs.shape[0], batch, n), dtype=np.float32)
    for t in range(inputs.shape[0]):
        gap_current = h @ gap_t - h * degree
        pre = inputs[t] @ w_in.T + h @ w_rec.T + cfg.gap_gain * gap_current + bias
        h_new = np.tanh(pre).astype(np.float32)
        h = (1.0 - cfg.leak) * h + cfg.leak * h_new
        states[t] = h
    return {
        "final": states[-1].astype(np.float64),
        "prequery": states[-2].astype(np.float64),
        "early": states[1].astype(np.float64),
    }


def ridge_fit(x: Array, y: Array, l2: float) -> Array:
    x_aug = np.column_stack([x, np.ones(x.shape[0])])
    reg = l2 * np.eye(x_aug.shape[1])
    reg[-1, -1] = 0.0
    return np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)


def ridge_predict(weights: Array, x: Array) -> Array:
    return np.column_stack([x, np.ones(x.shape[0])]) @ weights


def binary_accuracy(scores: Array, y: Array) -> float:
    return float(np.mean((scores > 0.0) == (y > 0.0)))


def multiclass_ridge_accuracy(x_train: Array, y_train: Array, x_test: Array, y_test: Array, k: int, l2: float) -> float:
    x_aug = np.column_stack([x_train, np.ones(x_train.shape[0])])
    target = -np.ones((x_train.shape[0], k), dtype=np.float64)
    target[np.arange(x_train.shape[0]), y_train] = 1.0
    reg = l2 * np.eye(x_aug.shape[1])
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ target)
    scores = np.column_stack([x_test, np.ones(x_test.shape[0])]) @ weights
    return float(np.mean(np.argmax(scores, axis=1) == y_test))


def cosine_retention(a: Array, b: Array) -> float:
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
    return float(np.mean(num / den))


def evaluate_gap(
    gap: Array,
    data: dict[str, tuple[Array, Array, Array]],
    reservoir: dict[str, Array],
    cfg: Config,
    include_test: bool,
) -> dict[str, float]:
    train = run_reservoir(data["train"][0], gap, reservoir, cfg)
    val = run_reservoir(data["val"][0], gap, reservoir, cfg)
    readout = ridge_fit(train["final"], data["train"][1], cfg.ridge_l2)
    out = {
        "val_accuracy": binary_accuracy(ridge_predict(readout, val["final"]), data["val"][1]),
        "state_variance": float(np.var(val["final"])),
        "cue_to_prequery_cosine_retention": cosine_retention(val["early"], val["prequery"]),
    }
    if include_test:
        test = run_reservoir(data["test"][0], gap, reservoir, cfg)
        out.update(
            {
                "test_accuracy": binary_accuracy(ridge_predict(readout, test["final"]), data["test"][1]),
                "sample_memory_accuracy": multiclass_ridge_accuracy(
                    train["prequery"],
                    data["train"][2],
                    test["prequery"],
                    data["test"][2],
                    cfg.n_classes,
                    cfg.ridge_l2,
                ),
                "test_state_variance": float(np.var(test["final"])),
                "test_cue_to_prequery_cosine_retention": cosine_retention(test["early"], test["prequery"]),
            }
        )
    return out


def conductance_metrics(gap: Array, distance: Array, directed: Array | None = None) -> dict[str, float]:
    n = gap.shape[0]
    tri = np.triu_indices(n, 1)
    weights = gap[tri]
    active = weights > 1e-8
    degree_count = np.sum(gap > 1e-8, axis=1)
    weighted_degree = gap.sum(axis=1)
    metrics = {
        "undirected_edges": int(np.sum(active)),
        "density": float(np.mean(active)),
        "mean_unweighted_degree": float(np.mean(degree_count)),
        "std_unweighted_degree": float(np.std(degree_count)),
        "mean_weighted_degree": float(np.mean(weighted_degree)),
        "max_weighted_degree": float(np.max(weighted_degree)),
        "total_conductance_upper": float(np.sum(weights)),
        "weighted_mean_distance": 0.0,
        "mean_edge_weight": float(np.mean(weights[active])) if np.any(active) else 0.0,
    }
    if np.sum(weights) > 1e-12:
        metrics["weighted_mean_distance"] = float(np.sum(weights * distance[tri]) / np.sum(weights))
    if directed is not None:
        chosen_edges = np.logical_or(directed, directed.T)
        mutual_edges = np.logical_and(directed, directed.T)
        metrics["directed_contacts"] = int(np.sum(directed))
        metrics["mutual_contact_fraction"] = float(np.sum(mutual_edges) / max(np.sum(chosen_edges), 1))
    return metrics


def expression_specific_metrics(decoded: dict[str, Any], gap: Array, distance: Array) -> dict[str, float]:
    tri = np.triu_indices(gap.shape[0], 1)
    weights = gap[tri]
    receptor = decoded["receptor"]
    ligand = decoded["ligand"]
    soft_type = decoded["soft_type"]
    rl = 0.5 * ((receptor @ ligand.T) + (ligand @ receptor.T))
    type_compat = soft_type @ soft_type.T
    out = {
        "weighted_receptor_ligand": 0.0,
        "weighted_type_compatibility": 0.0,
        "weighted_radius_pair": 0.0,
    }
    if np.sum(weights) > 1e-12:
        out["weighted_receptor_ligand"] = float(np.sum(weights * rl[tri]) / np.sum(weights))
        out["weighted_type_compatibility"] = float(np.sum(weights * type_compat[tri]) / np.sum(weights))
        radius_pair = np.sqrt(np.outer(decoded["radius"], decoded["radius"]))
        out["weighted_radius_pair"] = float(np.sum(weights * radius_pair[tri]) / np.sum(weights))
    out["mean_radius"] = float(np.mean(decoded["radius"]))
    out["std_radius"] = float(np.std(decoded["radius"]))
    return out


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "best": float(np.max(arr)),
        "worst": float(np.min(arr)),
    }


def search_candidates(
    name: str,
    count: int,
    seed: int,
    make_candidate: Callable[[np.random.Generator], dict[str, Any]],
    data: dict[str, tuple[Array, Array, Array]],
    reservoir: dict[str, Array],
    cfg: Config,
    distance: Array,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    rows = []
    best: dict[str, Any] | None = None
    for candidate in range(count):
        decoded = make_candidate(rng)
        evals = evaluate_gap(decoded["gap"], data, reservoir, cfg, include_test=False)
        row = {
            "candidate": candidate,
            "val_accuracy": evals["val_accuracy"],
            "state_variance": evals["state_variance"],
            "decoded": decoded,
        }
        rows.append(row)
        if best is None or row["val_accuracy"] > best["val_accuracy"]:
            best = row
    assert best is not None
    best_eval = evaluate_gap(best["decoded"]["gap"], data, reservoir, cfg, include_test=True)
    result = {
        "name": name,
        "candidate": best["candidate"],
        "eval": best_eval,
        "search_val_accuracy": summarize([r["val_accuracy"] for r in rows]),
        "metrics": conductance_metrics(best["decoded"]["gap"], distance, best["decoded"].get("directed")),
    }
    if "params" in best["decoded"]:
        result["params"] = best["decoded"]["params"]
    if "expression" in best["decoded"]:
        result["expression_metrics"] = expression_specific_metrics(best["decoded"], best["decoded"]["gap"], distance)
    return result


def run_one_seed(seed: int, cfg: Config, pos: Array, features: Array, distance: Array) -> dict[str, Any]:
    data = {
        "train": make_dmts(seed + 20_000, cfg.train_trials, cfg),
        "val": make_dmts(seed + 30_000, cfg.val_trials, cfg),
        "test": make_dmts(seed + 40_000, cfg.test_trials, cfg),
    }
    reservoir = make_reservoir(seed, pos, distance, cfg)
    no_gap = np.zeros((cfg.n_neurons, cfg.n_neurons), dtype=np.float32)
    seed_result: dict[str, Any] = {
        "seed": seed,
        "conditions": {
            "no_gap": {
                "eval": evaluate_gap(no_gap, data, reservoir, cfg, include_test=True),
                "metrics": conductance_metrics(no_gap, distance),
            }
        },
    }

    radius = radius_only_gap(distance, cfg)
    seed_result["conditions"]["radius_only_topk"] = {
        "eval": evaluate_gap(radius["gap"], data, reservoir, cfg, include_test=True),
        "metrics": conductance_metrics(radius["gap"], distance, radius["directed"]),
        "params": radius["params"],
    }

    seed_result["conditions"]["random_same_degree_topk"] = search_candidates(
        "random_same_degree_topk",
        cfg.random_candidates,
        seed + 50_000,
        lambda rng: random_topk_gap(rng, distance, cfg),
        data,
        reservoir,
        cfg,
        distance,
    )
    seed_result["conditions"]["expression_eligibility_topk"] = search_candidates(
        "expression_eligibility_topk",
        cfg.expression_candidates,
        seed + 60_000,
        lambda rng: expression_contact_gap(sample_expression_genome(rng, cfg, features.shape[1]), features, distance, cfg),
        data,
        reservoir,
        cfg,
        distance,
    )
    seed_result["conditions"]["coordinate_cppn_topk"] = search_candidates(
        "coordinate_cppn_topk",
        cfg.cppn_candidates,
        seed + 70_000,
        lambda rng: cppn_gap(sample_cppn_genome(rng, cfg), pos, distance, cfg),
        data,
        reservoir,
        cfg,
        distance,
    )
    seed_result["conditions"]["direct_edge_search_topk"] = search_candidates(
        "direct_edge_search_topk",
        cfg.direct_candidates,
        seed + 80_000,
        lambda rng: direct_gap(sample_direct_genome(rng, cfg.n_neurons), cfg.n_neurons, cfg),
        data,
        reservoir,
        cfg,
        distance,
    )
    return seed_result


def aggregate(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    conditions = list(seed_results[0]["conditions"].keys())
    agg: dict[str, Any] = {}
    for condition in conditions:
        agg[condition] = {}
        eval_keys = seed_results[0]["conditions"][condition]["eval"].keys()
        for key in eval_keys:
            agg[condition][key] = summarize(
                [r["conditions"][condition]["eval"][key] for r in seed_results]
            )
        metric_keys = seed_results[0]["conditions"][condition]["metrics"].keys()
        agg[condition]["topology"] = {
            key: summarize([r["conditions"][condition]["metrics"][key] for r in seed_results])
            for key in metric_keys
        }
        if "expression_metrics" in seed_results[0]["conditions"][condition]:
            expr_keys = seed_results[0]["conditions"][condition]["expression_metrics"].keys()
            agg[condition]["expression_contact"] = {
                key: summarize(
                    [r["conditions"][condition]["expression_metrics"][key] for r in seed_results]
                )
                for key in expr_keys
            }

    expr = np.asarray(
        [r["conditions"]["expression_eligibility_topk"]["eval"]["test_accuracy"] for r in seed_results]
    )
    deltas = {}
    for condition in conditions:
        if condition == "expression_eligibility_topk":
            continue
        other = np.asarray([r["conditions"][condition]["eval"]["test_accuracy"] for r in seed_results])
        deltas[f"expression_minus_{condition}"] = float(np.mean(expr - other))
    return {"conditions": agg, "paired_test_accuracy_deltas": deltas}


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def write_markdown(path: Path, results: dict[str, Any]) -> None:
    cfg = results["config"]
    agg = results["aggregate"]["conditions"]
    deltas = results["aggregate"]["paired_test_accuracy_deltas"]
    order = [
        "no_gap",
        "random_same_degree_topk",
        "radius_only_topk",
        "coordinate_cppn_topk",
        "direct_edge_search_topk",
        "expression_eligibility_topk",
    ]
    expr_acc = agg["expression_eligibility_topk"]["test_accuracy"]["mean"]
    best_other = max(agg[c]["test_accuracy"]["mean"] for c in order if c != "expression_eligibility_topk")
    weak = expr_acc < best_other + 0.02
    lines = [
        "# Eligibility-Derived Gap Contact Prototype",
        "",
        "This run tests expression-derived edge eligibility/contact for electrical coupling.",
        "Cells have positions; a compact expression decoder emits receptor, ligand, soft type,",
        "and radius/locality variables. Directed contact scores are hard top-k per cell, then",
        "symmetrized and normalized to a fixed total conductance.",
        "",
        "## Configuration",
        "",
        f"- Seeds: {cfg['seeds']}",
        f"- Neurons/classes: {cfg['n_neurons']}/{cfg['n_classes']}",
        f"- DMTS delay/train/val/test: {cfg['delay_steps']}/{cfg['train_trials']}/{cfg['val_trials']}/{cfg['test_trials']}",
        f"- Top-k per cell: {cfg['topk']}",
        f"- Total conductance upper triangle: {cfg['target_total_conductance']}",
        f"- Candidate search: expression={cfg['expression_candidates']}, cppn={cfg['cppn_candidates']}, direct={cfg['direct_candidates']}, random={cfg['random_candidates']}",
        f"- Gene counts: expression={results['gene_counts']['expression']}, coordinate_cppn={results['gene_counts']['coordinate_cppn']}, direct_edge={results['gene_counts']['direct_edge']}",
        f"- Runtime seconds: {results['runtime_seconds']:.2f}",
        "",
        "## Readout Results",
        "",
        "| Condition | Test accuracy | Val accuracy | Sample memory | State variance |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in order:
        row = agg[condition]
        lines.append(
            f"| `{condition}` | "
            f"{row['test_accuracy']['mean']:.4f} +/- {row['test_accuracy']['std']:.4f} | "
            f"{row['val_accuracy']['mean']:.4f} +/- {row['val_accuracy']['std']:.4f} | "
            f"{row['sample_memory_accuracy']['mean']:.4f} +/- {row['sample_memory_accuracy']['std']:.4f} | "
            f"{row['test_state_variance']['mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Paired Test Accuracy Deltas",
            "",
        ]
    )
    for key, value in deltas.items():
        lines.append(f"- `{key}`: {value:+.4f}")
    lines.extend(
        [
            "",
            "## Selected Topology",
            "",
            "| Condition | Edges | Mean degree | Weighted distance | Mutual contact frac |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for condition in order:
        topo = agg[condition]["topology"]
        mutual = topo.get("mutual_contact_fraction", {"mean": 0.0})
        lines.append(
            f"| `{condition}` | "
            f"{topo['undirected_edges']['mean']:.1f} | "
            f"{topo['mean_unweighted_degree']['mean']:.2f} | "
            f"{topo['weighted_mean_distance']['mean']:.3f} | "
            f"{mutual['mean']:.3f} |"
        )
    expr_contact = agg["expression_eligibility_topk"].get("expression_contact", {})
    if expr_contact:
        lines.extend(
            [
                "",
                "## Expression Contact Diagnostics",
                "",
                f"- Weighted receptor-ligand complementarity: {expr_contact['weighted_receptor_ligand']['mean']:.3f} +/- {expr_contact['weighted_receptor_ligand']['std']:.3f}.",
                f"- Weighted type compatibility: {expr_contact['weighted_type_compatibility']['mean']:.3f} +/- {expr_contact['weighted_type_compatibility']['std']:.3f}.",
                f"- Weighted radius pair: {expr_contact['weighted_radius_pair']['mean']:.3f} +/- {expr_contact['weighted_radius_pair']['std']:.3f}.",
                f"- Mean cell radius: {expr_contact['mean_radius']['mean']:.3f} +/- {expr_contact['mean_radius']['std']:.3f}.",
            ]
        )
    lines.extend(["", "## Interpretation", ""])
    if weak:
        lines.extend(
            [
                "Result is weak for the eligibility-contact claim. The expression-derived top-k rule did not clear the best non-expression baseline by a meaningful margin (2 percentage points).",
                "",
                "Suggested replacement: use this track as a compression/phenotype-constrained control, not as the main performance result. A better next experiment is to fit expression-contact rules to direct-evolved useful gap matrices, or switch the task to one with known spatial contact structure such as pattern completion/local denoising where receptor-ligand locality has a clearer role.",
            ]
        )
    else:
        lines.extend(
            [
                "The expression-derived eligibility rule beats the strongest non-expression baseline by at least 2 percentage points in this small run. That is enough to justify a larger sweep, but not enough for a final claim without stronger seeds and task diversity.",
            ]
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run(cfg: Config, results_dir: Path) -> dict[str, Any]:
    start = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    pos = make_positions(cfg.n_neurons)
    features = position_features(pos)
    distance = pair_distance(pos)
    seed_results = [run_one_seed(seed, cfg, pos, features, distance) for seed in cfg.seeds]
    elapsed = time.perf_counter() - start
    results = {
        "config": asdict(cfg),
        "gene_counts": {
            "expression": expression_gene_count(cfg, features.shape[1]),
            "coordinate_cppn": cppn_gene_count(cfg),
            "direct_edge": direct_gene_count(cfg.n_neurons),
        },
        "aggregate": aggregate(seed_results),
        "per_seed": seed_results,
        "runtime_seconds": float(elapsed),
    }
    jsonable = to_jsonable(results)
    (results_dir / "eligibility_gap_results.json").write_text(
        json.dumps(jsonable, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(results_dir / "FINDINGS.md", jsonable)
    return jsonable


def parse_seeds(text: str) -> tuple[int, ...]:
    if not text:
        return ()
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--seeds", default=",".join(str(s) for s in Config.seeds))
    parser.add_argument("--n-neurons", type=int, default=Config.n_neurons)
    parser.add_argument("--delay-steps", type=int, default=Config.delay_steps)
    parser.add_argument("--train-trials", type=int, default=Config.train_trials)
    parser.add_argument("--val-trials", type=int, default=Config.val_trials)
    parser.add_argument("--test-trials", type=int, default=Config.test_trials)
    parser.add_argument("--expression-candidates", type=int, default=Config.expression_candidates)
    parser.add_argument("--cppn-candidates", type=int, default=Config.cppn_candidates)
    parser.add_argument("--direct-candidates", type=int, default=Config.direct_candidates)
    parser.add_argument("--random-candidates", type=int, default=Config.random_candidates)
    parser.add_argument("--topk", type=int, default=Config.topk)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = replace(
        Config(),
        seeds=parse_seeds(args.seeds),
        n_neurons=args.n_neurons,
        delay_steps=args.delay_steps,
        train_trials=args.train_trials,
        val_trials=args.val_trials,
        test_trials=args.test_trials,
        expression_candidates=args.expression_candidates,
        cppn_candidates=args.cppn_candidates,
        direct_candidates=args.direct_candidates,
        random_candidates=args.random_candidates,
        topk=args.topk,
    )
    results = run(cfg, args.results_dir)
    agg = results["aggregate"]["conditions"]
    print(f"wrote {args.results_dir / 'eligibility_gap_results.json'}")
    print(f"wrote {args.results_dir / 'FINDINGS.md'}")
    print(f"runtime_seconds={results['runtime_seconds']:.2f}")
    print(
        "test_accuracy "
        f"no_gap={agg['no_gap']['test_accuracy']['mean']:.4f} "
        f"random={agg['random_same_degree_topk']['test_accuracy']['mean']:.4f} "
        f"radius={agg['radius_only_topk']['test_accuracy']['mean']:.4f} "
        f"cppn={agg['coordinate_cppn_topk']['test_accuracy']['mean']:.4f} "
        f"direct={agg['direct_edge_search_topk']['test_accuracy']['mean']:.4f} "
        f"expression={agg['expression_eligibility_topk']['test_accuracy']['mean']:.4f}"
    )


if __name__ == "__main__":
    main()
