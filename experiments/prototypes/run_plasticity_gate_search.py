#!/usr/bin/env python3
"""
Search compact developmental plasticity-gate rules.

This is a self-contained follow-up to the dev_plasticity stress setup. The
reservoir/task dynamics are intentionally kept close to that setup, but the
four-feature gate rule is selected by a small derivative-free outer search
instead of being hand-set.
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


HAND_SET_WEIGHTS = np.asarray([-1.55, 4.35, -3.10, 0.45], dtype=np.float64)
FEATURE_NAMES = (
    "bias",
    "sample_morphogen",
    "distractor_morphogen",
    "sinusoidal_expression",
)


@dataclass(frozen=True)
class Config:
    n_neurons: int = 64
    n_classes: int = 4
    delay_steps: int = 32
    train_trials: int = 32
    test_trials: int = 1000
    search_test_trials: int = 192
    validation_seeds: tuple[int, ...] = tuple(range(16))
    search_seeds: tuple[int, ...] = tuple(range(4))
    leak: float = 0.34
    recurrent_radius: float = 0.58
    input_scale: float = 1.35
    distractor_scale: float = 1.80
    query_scale: float = 0.15
    input_noise: float = 0.06
    distractor_prob: float = 0.85
    fast_lr: float = 0.90
    fast_decay: float = 0.965
    trace_lr: float = 0.52
    trace_gain: float = 0.95
    ridge_l2: float = 0.20
    search_random_candidates: int = 80
    search_generations: int = 8
    search_population: int = 24
    elite_fraction: float = 0.25
    initial_sigma: float = 2.25


@dataclass(frozen=True)
class TaskBundle:
    seed: int
    reservoir: dict[str, np.ndarray]
    train_inputs: np.ndarray
    train_labels: np.ndarray
    test_inputs: np.ndarray
    test_labels: np.ndarray


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def make_development(n: int) -> dict[str, np.ndarray]:
    x = np.linspace(-1.0, 1.0, n)
    sample = np.exp(-((x + 0.58) / 0.34) ** 2)
    distractor = np.exp(-((x - 0.28) / 0.38) ** 2)
    sinusoidal = np.sin(2.5 * math.pi * (x + 1.0))
    features = np.column_stack([np.ones(n), sample, distractor, sinusoidal])
    return {
        "position": x,
        "sample_morphogen": sample,
        "distractor_morphogen": distractor,
        "sinusoidal_expression": sinusoidal,
        "features": features,
    }


def gates_from_weights(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return sigmoid(features @ np.asarray(weights, dtype=np.float64))


def spectral_radius(matrix: np.ndarray) -> float:
    eigvals = np.linalg.eigvals(matrix)
    return float(np.max(np.abs(eigvals)))


def make_reservoir(seed: int, cfg: Config, dev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 10_000)
    n = cfg.n_neurons
    k = cfg.n_classes
    x = dev["position"]
    sample = dev["sample_morphogen"]
    distractor = dev["distractor_morphogen"]

    distance = np.abs(x[:, None] - x[None, :])
    local_mask = np.exp(-(distance / 0.48) ** 2)
    w_rec = rng.normal(0.0, 1.0, size=(n, n)) * local_mask
    np.fill_diagonal(w_rec, 0.0)
    radius = spectral_radius(w_rec)
    w_rec *= cfg.recurrent_radius / max(radius, 1e-9)

    n_inputs = 2 * k + 1
    w_in = rng.normal(0.0, 0.16, size=(n, n_inputs))
    class_vectors = rng.normal(0.0, 1.0, size=(k, n))
    distractor_vectors = rng.normal(0.0, 1.0, size=(k, n))
    class_vectors /= np.linalg.norm(class_vectors, axis=1, keepdims=True) + 1e-9
    distractor_vectors /= np.linalg.norm(distractor_vectors, axis=1, keepdims=True) + 1e-9

    for cls in range(k):
        w_in[:, cls] += cfg.input_scale * sample * class_vectors[cls] * math.sqrt(n)
        w_in[:, k + cls] += (
            cfg.distractor_scale
            * distractor
            * distractor_vectors[cls]
            * math.sqrt(n)
        )
    w_in[:, -1] += cfg.query_scale * rng.normal(0.0, 1.0, size=n)
    bias = 0.025 * rng.normal(0.0, 1.0, size=n)
    return {"w_rec": w_rec, "w_in": w_in, "bias": bias}


def make_trials(seed: int, n_trials: int, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = cfg.n_classes
    t_steps = cfg.delay_steps + 2
    n_inputs = 2 * k + 1
    labels = np.arange(n_trials, dtype=np.int64) % k
    rng.shuffle(labels)

    inputs = rng.normal(0.0, cfg.input_noise, size=(n_trials, t_steps, n_inputs))
    for i, label in enumerate(labels):
        inputs[i, 0, label] += 1.0
        for t in range(1, cfg.delay_steps + 1):
            if rng.random() < cfg.distractor_prob:
                distractor_cls = int(rng.integers(0, k))
                inputs[i, t, k + distractor_cls] += 1.0
        inputs[i, -1, -1] += 1.0
    return inputs.astype(np.float64), labels


def make_bundles(
    seeds: tuple[int, ...],
    cfg: Config,
    dev: dict[str, np.ndarray],
    test_trials: int,
) -> list[TaskBundle]:
    bundle_cfg = replace(cfg, test_trials=test_trials)
    bundles = []
    for seed in seeds:
        train_inputs, train_labels = make_trials(
            seed + 30_000, bundle_cfg.train_trials, bundle_cfg
        )
        test_inputs, test_labels = make_trials(
            seed + 40_000, bundle_cfg.test_trials, bundle_cfg
        )
        bundles.append(
            TaskBundle(
                seed=seed,
                reservoir=make_reservoir(seed, bundle_cfg, dev),
                train_inputs=train_inputs,
                train_labels=train_labels,
                test_inputs=test_inputs,
                test_labels=test_labels,
            )
        )
    return bundles


def simulate(
    inputs: np.ndarray,
    reservoir: dict[str, np.ndarray],
    gates: np.ndarray,
    cfg: Config,
) -> dict[str, np.ndarray]:
    batch, t_steps, _ = inputs.shape
    n = cfg.n_neurons
    h = np.zeros((batch, n), dtype=np.float64)
    fast = np.zeros((batch, n, n), dtype=np.float64)
    trace = np.zeros((batch, n), dtype=np.float64)
    gate_outer = np.outer(gates, gates)
    states = np.zeros((batch, t_steps, n), dtype=np.float64)
    fast_energy = np.zeros(t_steps, dtype=np.float64)

    w_rec = reservoir["w_rec"]
    w_in = reservoir["w_in"]
    bias = reservoir["bias"]

    for t in range(t_steps):
        recurrent = h @ w_rec.T
        plastic = np.einsum("bij,bj->bi", fast, h, optimize=True)
        drive = inputs[:, t, :] @ w_in.T
        h_new = np.tanh(recurrent + plastic + cfg.trace_gain * trace + drive + bias)
        h = (1.0 - cfg.leak) * h + cfg.leak * h_new
        states[:, t, :] = h

        hebb = np.einsum("bi,bj->bij", h, h, optimize=True)
        fast = cfg.fast_decay * fast + (cfg.fast_lr / n) * hebb * gate_outer
        trace = cfg.fast_decay * trace + cfg.trace_lr * h * gates
        fast_energy[t] = float(np.mean(np.linalg.norm(fast, axis=(1, 2))))

    return {
        "readout_state": states[:, -1, :],
        "prequery_state": states[:, -2, :],
        "early_state": states[:, 1, :],
        "fast_energy": fast_energy,
    }


def fit_ridge_scores(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    n_classes: int,
    l2: float,
) -> np.ndarray:
    x_aug = np.column_stack([x_train, np.ones(x_train.shape[0])])
    target = -np.ones((x_train.shape[0], n_classes), dtype=np.float64)
    target[np.arange(x_train.shape[0]), y_train] = 1.0
    gram = x_aug.T @ x_aug
    reg = l2 * np.eye(gram.shape[0])
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(gram + reg, x_aug.T @ target)
    return np.column_stack([x_test, np.ones(x_test.shape[0])]) @ weights


def readout_accuracy(
    train: dict[str, np.ndarray],
    train_labels: np.ndarray,
    test: dict[str, np.ndarray],
    test_labels: np.ndarray,
    cfg: Config,
) -> float:
    scores = fit_ridge_scores(
        train["readout_state"],
        train_labels,
        test["readout_state"],
        cfg.n_classes,
        cfg.ridge_l2,
    )
    return float(np.mean(np.argmax(scores, axis=1) == test_labels))


def class_separation(states: np.ndarray, labels: np.ndarray, n_classes: int) -> float:
    centroids = []
    within = []
    for cls in range(n_classes):
        cls_states = states[labels == cls]
        centroid = np.mean(cls_states, axis=0)
        centroids.append(centroid)
        within.append(np.mean(np.sum((cls_states - centroid) ** 2, axis=1)))
    centroids_arr = np.asarray(centroids)
    between = 0.0
    n_pairs = 0
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            between += float(np.sum((centroids_arr[i] - centroids_arr[j]) ** 2))
            n_pairs += 1
    return (between / max(n_pairs, 1)) / (float(np.mean(within)) + 1e-9)


def cosine_retention(a: np.ndarray, b: np.ndarray) -> float:
    numerator = np.sum(a * b, axis=1)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
    return float(np.mean(numerator / denom))


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def evaluate_gate_on_bundles(
    gates: np.ndarray,
    bundles: list[TaskBundle],
    cfg: Config,
    include_dynamics: bool = False,
) -> dict[str, float]:
    accuracies = []
    separations = []
    retentions = []
    energies = []
    for bundle in bundles:
        train = simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
        test = simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
        accuracies.append(
            readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg)
        )
        if include_dynamics:
            separations.append(
                class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes)
            )
            retentions.append(cosine_retention(test["early_state"], test["prequery_state"]))
            energies.append(float(test["fast_energy"][-1]))
    out = {
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0,
    }
    if include_dynamics:
        out.update(
            {
                "separation_mean": float(np.mean(separations)),
                "retention_mean": float(np.mean(retentions)),
                "fast_energy_mean": float(np.mean(energies)),
            }
        )
    return out


def search_fitness(weights: np.ndarray, dev: dict[str, np.ndarray], bundles: list[TaskBundle], cfg: Config) -> float:
    gates = gates_from_weights(dev["features"], weights)
    metrics = evaluate_gate_on_bundles(gates, bundles, cfg, include_dynamics=True)
    mean_gate = float(np.mean(gates))
    std_gate = float(np.std(gates))
    boundary_penalty = max(0.0, 0.08 - mean_gate) + max(0.0, mean_gate - 0.82)
    variance_penalty = max(0.0, 0.12 - std_gate)
    weight_penalty = 0.0005 * float(np.mean(np.square(weights)))
    return (
        metrics["accuracy_mean"]
        + 0.045 * math.tanh(metrics["separation_mean"] / 2.0)
        + 0.010 * metrics["retention_mean"]
        - 0.30 * boundary_penalty
        - 0.35 * variance_penalty
        - weight_penalty
    )


def run_search(dev: dict[str, np.ndarray], bundles: list[TaskBundle], cfg: Config, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    best_weights = HAND_SET_WEIGHTS.copy()
    best_fitness = search_fitness(best_weights, dev, bundles, cfg)
    trace = [
        {
            "stage": "init_hand_set",
            "eval": 0,
            "fitness": best_fitness,
            "weights": best_weights.tolist(),
        }
    ]

    candidates = [np.zeros(4), HAND_SET_WEIGHTS.copy(), np.array([-1.0, 3.5, -3.5, 0.0])]
    while len(candidates) < cfg.search_random_candidates:
        candidates.append(rng.normal(0.0, cfg.initial_sigma, size=4))

    scored = []
    eval_count = 0
    for candidate in candidates:
        fitness = search_fitness(candidate, dev, bundles, cfg)
        eval_count += 1
        scored.append((fitness, candidate.copy()))
        if fitness > best_fitness:
            best_fitness = fitness
            best_weights = candidate.copy()
    scored.sort(key=lambda item: item[0], reverse=True)
    trace.append(
        {
            "stage": "random",
            "eval": eval_count,
            "fitness": best_fitness,
            "weights": best_weights.tolist(),
        }
    )

    elite_n = max(2, int(round(cfg.search_population * cfg.elite_fraction)))
    mean = np.mean([w for _, w in scored[:elite_n]], axis=0)
    sigma = np.full(4, cfg.initial_sigma * 0.75)

    for generation in range(cfg.search_generations):
        population = rng.normal(mean, sigma, size=(cfg.search_population, 4))
        population[0] = best_weights
        gen_scored = []
        for candidate in population:
            candidate = np.clip(candidate, -8.0, 8.0)
            fitness = search_fitness(candidate, dev, bundles, cfg)
            eval_count += 1
            gen_scored.append((fitness, candidate.copy()))
            if fitness > best_fitness:
                best_fitness = fitness
                best_weights = candidate.copy()
        gen_scored.sort(key=lambda item: item[0], reverse=True)
        elites = np.asarray([w for _, w in gen_scored[:elite_n]])
        mean = 0.70 * np.mean(elites, axis=0) + 0.30 * best_weights
        sigma = np.maximum(0.20, 0.65 * sigma + 0.35 * np.std(elites, axis=0))
        trace.append(
            {
                "stage": f"es_generation_{generation + 1}",
                "eval": eval_count,
                "fitness": best_fitness,
                "weights": best_weights.tolist(),
                "sigma": sigma.tolist(),
            }
        )

    gates = gates_from_weights(dev["features"], best_weights)
    return {
        "method": "random_warm_start_plus_diagonal_elite_es",
        "search_seed": seed,
        "evaluations": eval_count,
        "best_fitness": float(best_fitness),
        "best_weights": best_weights.tolist(),
        "best_gate_summary": gate_summary(gates, dev),
        "trace": trace,
    }


def random_expression_gates(
    evolved_weights: np.ndarray,
    n: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed + 70_000)
    raw = rng.normal(0.0, 1.0, size=(3, n))
    kernel_x = np.linspace(-2.0, 2.0, 11)
    kernel = np.exp(-(kernel_x**2))
    kernel /= np.sum(kernel)
    smooth = np.vstack([np.convolve(row, kernel, mode="same") for row in raw])
    smooth = (smooth - smooth.mean(axis=1, keepdims=True)) / (smooth.std(axis=1, keepdims=True) + 1e-9)
    features = np.column_stack([np.ones(n), smooth.T])
    return gates_from_weights(features, evolved_weights)


def matched_random_gate_field(reference_gates: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 80_000)
    field = rng.normal(0.0, 1.0, size=reference_gates.shape[0])
    order = np.argsort(field)
    values = np.sort(reference_gates)
    out = np.empty_like(reference_gates)
    out[order] = values
    return out


def gates_for_condition(
    condition: str,
    evolved_gates: np.ndarray,
    hand_gates: np.ndarray,
    evolved_weights: np.ndarray,
    seed: int,
) -> np.ndarray:
    if condition == "searched_heterogeneous":
        return evolved_gates.copy()
    if condition == "hand_set_heterogeneous":
        return hand_gates.copy()
    if condition == "homogeneous_mean":
        return np.full_like(evolved_gates, float(np.mean(evolved_gates)))
    if condition == "shuffled_searched":
        rng = np.random.default_rng(seed + 20_000)
        shuffled = evolved_gates.copy()
        rng.shuffle(shuffled)
        return shuffled
    if condition == "random_expression_field":
        return random_expression_gates(evolved_weights, evolved_gates.shape[0], seed)
    if condition == "random_gate_field":
        return matched_random_gate_field(evolved_gates, seed)
    if condition == "no_plasticity":
        return np.zeros_like(evolved_gates)
    raise ValueError(f"unknown condition {condition!r}")


def evaluate_conditions(
    evolved_weights: np.ndarray,
    dev: dict[str, np.ndarray],
    bundles: list[TaskBundle],
    cfg: Config,
) -> tuple[list[dict], dict]:
    evolved_gates = gates_from_weights(dev["features"], evolved_weights)
    hand_gates = gates_from_weights(dev["features"], HAND_SET_WEIGHTS)
    conditions = (
        "searched_heterogeneous",
        "hand_set_heterogeneous",
        "homogeneous_mean",
        "shuffled_searched",
        "random_expression_field",
        "random_gate_field",
        "no_plasticity",
    )
    per_seed = []
    for bundle in bundles:
        seed_result = {"seed": bundle.seed, "conditions": {}}
        for condition in conditions:
            gates = gates_for_condition(
                condition,
                evolved_gates,
                hand_gates,
                evolved_weights,
                bundle.seed,
            )
            train = simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
            test = simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
            seed_result["conditions"][condition] = {
                "readout_accuracy": readout_accuracy(
                    train, bundle.train_labels, test, bundle.test_labels, cfg
                ),
                "prequery_class_separation": class_separation(
                    test["prequery_state"], bundle.test_labels, cfg.n_classes
                ),
                "cue_to_prequery_cosine_retention": cosine_retention(
                    test["early_state"], test["prequery_state"]
                ),
                "final_fast_weight_energy": float(test["fast_energy"][-1]),
                "gate_mean": float(np.mean(gates)),
                "gate_std": float(np.std(gates)),
                "gate_min": float(np.min(gates)),
                "gate_max": float(np.max(gates)),
            }
        per_seed.append(seed_result)

    aggregate = {}
    for condition in conditions:
        aggregate[condition] = {}
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
            "gate_mean",
            "gate_std",
        ):
            aggregate[condition][metric] = summarize(
                [r["conditions"][condition][metric] for r in per_seed]
            )
    return per_seed, aggregate


def paired_deltas(per_seed: list[dict]) -> dict:
    metrics = (
        "readout_accuracy",
        "prequery_class_separation",
        "cue_to_prequery_cosine_retention",
    )
    baselines = (
        "hand_set_heterogeneous",
        "homogeneous_mean",
        "shuffled_searched",
        "random_expression_field",
        "random_gate_field",
        "no_plasticity",
    )
    out = {}
    for metric in metrics:
        evolved = np.asarray(
            [r["conditions"]["searched_heterogeneous"][metric] for r in per_seed]
        )
        out[metric] = {}
        for baseline in baselines:
            base = np.asarray([r["conditions"][baseline][metric] for r in per_seed])
            out[metric][f"searched_minus_{baseline}"] = float(np.mean(evolved - base))
    return out


def gate_summary(gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "gate_mean": float(np.mean(gates)),
        "gate_std": float(np.std(gates)),
        "gate_min": float(np.min(gates)),
        "gate_max": float(np.max(gates)),
        "corr_gate_sample_morphogen": float(
            np.corrcoef(gates, dev["sample_morphogen"])[0, 1]
        ),
        "corr_gate_distractor_morphogen": float(
            np.corrcoef(gates, dev["distractor_morphogen"])[0, 1]
        ),
        "corr_gate_sinusoidal_expression": float(
            np.corrcoef(gates, dev["sinusoidal_expression"])[0, 1]
        ),
    }


def build_results(cfg: Config, search: dict, aggregate: dict, per_seed: list[dict], elapsed: float, dev: dict[str, np.ndarray]) -> dict:
    evolved_weights = np.asarray(search["best_weights"], dtype=np.float64)
    evolved_gates = gates_from_weights(dev["features"], evolved_weights)
    hand_gates = gates_from_weights(dev["features"], HAND_SET_WEIGHTS)
    return {
        "config": asdict(cfg),
        "feature_names": list(FEATURE_NAMES),
        "hand_set_weights": HAND_SET_WEIGHTS.tolist(),
        "search": search,
        "development_summary": {
            "searched": gate_summary(evolved_gates, dev),
            "hand_set": gate_summary(hand_gates, dev),
        },
        "aggregate": aggregate,
        "paired_deltas": paired_deltas(per_seed),
        "per_seed": per_seed,
        "runtime_seconds": elapsed,
    }


def write_markdown(results: dict, path: Path) -> None:
    agg = results["aggregate"]
    deltas = results["paired_deltas"]
    dev = results["development_summary"]
    search = results["search"]
    searched = dev["searched"]
    hand = dev["hand_set"]

    lines = [
        "# Plasticity Gate Search Results",
        "",
        f"Self-contained NumPy experiment based on the `dev_plasticity` stress setup. The task uses {results['config']['train_trials']} training trials, {results['config']['delay_steps']} delay steps, high distractor probability, weak query input, {len(results['config']['validation_seeds'])} validation seeds, and {len(results['config']['search_seeds'])} search seeds. A random warm start plus diagonal elite ES searched the compact four-feature gate rule.",
        "",
        "## Gate Rule",
        "",
        f"- Features: `{', '.join(results['feature_names'])}`.",
        f"- Searched weights: `{[round(x, 4) for x in search['best_weights']]}`.",
        f"- Hand-set weights: `{[round(x, 4) for x in results['hand_set_weights']]}`.",
        f"- Search evaluations: {search['evaluations']}; best search fitness: {search['best_fitness']:.4f}.",
        "",
        "## Alignment",
        "",
        f"- Searched gates: mean {searched['gate_mean']:.3f}, std {searched['gate_std']:.3f}, min/max {searched['gate_min']:.3f}/{searched['gate_max']:.3f}.",
        f"- Searched gate/sample correlation: {searched['corr_gate_sample_morphogen']:.3f}.",
        f"- Searched gate/distractor correlation: {searched['corr_gate_distractor_morphogen']:.3f}.",
        f"- Hand-set gate/sample correlation: {hand['corr_gate_sample_morphogen']:.3f}; hand-set gate/distractor correlation: {hand['corr_gate_distractor_morphogen']:.3f}.",
        "",
        "## Validation Results",
        "",
    ]
    for condition in (
        "searched_heterogeneous",
        "hand_set_heterogeneous",
        "homogeneous_mean",
        "shuffled_searched",
        "random_expression_field",
        "random_gate_field",
        "no_plasticity",
    ):
        acc = agg[condition]["readout_accuracy"]
        sep = agg[condition]["prequery_class_separation"]
        ret = agg[condition]["cue_to_prequery_cosine_retention"]
        lines.append(
            f"- `{condition}`: accuracy {acc['mean']:.3f} +/- {acc['std']:.3f}; "
            f"class separation {sep['mean']:.3f} +/- {sep['std']:.3f}; "
            f"cue retention {ret['mean']:.3f} +/- {ret['std']:.3f}."
        )

    acc_delta = deltas["readout_accuracy"]
    sep_delta = deltas["prequery_class_separation"]
    lines.extend(
        [
            "",
            "## Paired Searched-Gate Deltas",
            "",
            f"- Accuracy vs hand-set hetero: {acc_delta['searched_minus_hand_set_heterogeneous']:+.3f}.",
            f"- Accuracy vs homogeneous mean: {acc_delta['searched_minus_homogeneous_mean']:+.3f}.",
            f"- Accuracy vs shuffled searched gate: {acc_delta['searched_minus_shuffled_searched']:+.3f}.",
            f"- Accuracy vs random expression field: {acc_delta['searched_minus_random_expression_field']:+.3f}.",
            f"- Accuracy vs random gate field: {acc_delta['searched_minus_random_gate_field']:+.3f}.",
            f"- Accuracy vs no plasticity: {acc_delta['searched_minus_no_plasticity']:+.3f}.",
            f"- Class separation vs homogeneous mean: {sep_delta['searched_minus_homogeneous_mean']:+.3f}.",
            f"- Class separation vs shuffled searched gate: {sep_delta['searched_minus_shuffled_searched']:+.3f}.",
            "",
            "## Interpretation",
            "",
        ]
    )
    aligned_sample = searched["corr_gate_sample_morphogen"] > 0.25
    suppresses_distractor = searched["corr_gate_distractor_morphogen"] < -0.25
    improves_accuracy = acc_delta["searched_minus_homogeneous_mean"] > 0.0 and acc_delta["searched_minus_shuffled_searched"] > 0.0
    improves_separation = sep_delta["searched_minus_homogeneous_mean"] > 0.0 and sep_delta["searched_minus_shuffled_searched"] > 0.0
    lines.append(
        "The searched gates "
        + ("do" if aligned_sample else "do not")
        + " align positively with the sample morphogen and "
        + ("do" if suppresses_distractor else "do not")
        + " suppress the distractor morphogen by correlation."
    )
    lines.append(
        "They "
        + ("improve" if improves_accuracy else "do not improve")
        + " validation accuracy against both homogeneous and shuffled searched-gate controls, and they "
        + ("improve" if improves_separation else "do not improve")
        + " class separation against those same controls."
    )
    lines.append("")
    lines.append(f"Runtime: {results['runtime_seconds']:.2f} seconds on CPU.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS_DIR / "plasticity_gate_search_results.json")
    parser.add_argument("--note", type=Path, default=ROOT / "RESULTS.md")
    parser.add_argument("--search-seed", type=int, default=123)
    parser.add_argument("--validation-seeds", type=int, default=None, help="Use validation seeds range(N).")
    parser.add_argument("--search-seeds", type=int, default=None, help="Use search seeds range(N).")
    parser.add_argument("--search-random-candidates", type=int, default=None)
    parser.add_argument("--search-generations", type=int, default=None)
    parser.add_argument("--search-population", type=int, default=None)
    parser.add_argument("--search-test-trials", type=int, default=None)
    parser.add_argument("--test-trials", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="Short smoke run.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.validation_seeds is not None:
        overrides["validation_seeds"] = tuple(range(args.validation_seeds))
    if args.search_seeds is not None:
        overrides["search_seeds"] = tuple(range(args.search_seeds))
    for field_name in (
        "search_random_candidates",
        "search_generations",
        "search_population",
        "search_test_trials",
        "test_trials",
    ):
        value = getattr(args, field_name)
        if value is not None:
            overrides[field_name] = value
    if args.quick:
        overrides.update(
            {
                "validation_seeds": tuple(range(4)),
                "search_seeds": tuple(range(2)),
                "search_random_candidates": 16,
                "search_generations": 2,
                "search_population": 8,
                "search_test_trials": 64,
                "test_trials": 160,
            }
        )
    cfg = Config(**overrides)

    start = time.perf_counter()
    dev = make_development(cfg.n_neurons)
    search_bundles = make_bundles(cfg.search_seeds, cfg, dev, cfg.search_test_trials)
    search = run_search(dev, search_bundles, cfg, args.search_seed)
    validation_bundles = make_bundles(cfg.validation_seeds, cfg, dev, cfg.test_trials)
    per_seed, aggregate = evaluate_conditions(
        np.asarray(search["best_weights"], dtype=np.float64),
        dev,
        validation_bundles,
        cfg,
    )
    elapsed = time.perf_counter() - start
    results = build_results(cfg, search, aggregate, per_seed, elapsed, dev)

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_markdown(results, args.note)

    acc = aggregate["searched_heterogeneous"]["readout_accuracy"]
    hom_delta = results["paired_deltas"]["readout_accuracy"]["searched_minus_homogeneous_mean"]
    shuffled_delta = results["paired_deltas"]["readout_accuracy"]["searched_minus_shuffled_searched"]
    print(
        f"wrote {args.results} and {args.note}; "
        f"searched accuracy {acc['mean']:.3f} +/- {acc['std']:.3f}; "
        f"delta vs homogeneous {hom_delta:+.3f}; "
        f"delta vs shuffled {shuffled_delta:+.3f}; "
        f"runtime {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
