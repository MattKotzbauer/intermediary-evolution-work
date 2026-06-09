#!/usr/bin/env python3
"""Constructive binding-task sweep for developmental plasticity gates.

This phase looks for an extension beyond the original single-cue memory task:
small associative/retrieval tasks where the query must select among multiple
stored cues. The implementation is intentionally compact and uses the same
reservoir, gate features, and fast-plasticity equations as the paper scripts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "experiments" / "prototypes"
OUT = ROOT / "results" / "sweeps" / "phase2_constructive_binding_tasks"
RESULTS = OUT / "results"
SEARCH_RESULTS = SRC / "results" / "plasticity_gate_search_results.json"

sys.path.insert(0, str(SRC))
import run_plasticity_gate_search as base  # noqa: E402


CONDITIONS = (
    "expression_fixed_full",
    "expression_searched_full",
    "homogeneous_full",
    "shuffled_full",
    "no_plasticity_full",
    "expression_searched_trace_only",
    "homogeneous_trace_only",
    "no_plasticity_trace_only",
)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    kind: str
    n_items: int
    delay_steps: int
    distractor_prob: float
    distractor_scale: float
    input_scale: float
    value_scale: float
    query_scale: float
    pair_gap: int = 1
    train_trials: int = 48
    search_test_trials: int = 160
    test_trials: int = 320


@dataclass(frozen=True)
class BindingBundle:
    seed: int
    train_inputs: np.ndarray
    train_labels: np.ndarray
    test_inputs: np.ndarray
    test_labels: np.ndarray
    reservoir: dict[str, np.ndarray]


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def inferred_classes(train_labels: np.ndarray, test_labels: np.ndarray) -> int:
    return int(max(np.max(train_labels), np.max(test_labels)) + 1)


def readout_accuracy(
    train: dict[str, np.ndarray],
    train_labels: np.ndarray,
    test: dict[str, np.ndarray],
    test_labels: np.ndarray,
) -> float:
    scores = base.fit_ridge_scores(
        train["readout_state"],
        train_labels,
        test["readout_state"],
        inferred_classes(train_labels, test_labels),
        0.20,
    )
    return float(np.mean(np.argmax(scores, axis=1) == test_labels))


def observed_class_separation(states: np.ndarray, labels: np.ndarray) -> float:
    classes = np.unique(labels)
    if classes.size < 2:
        return 0.0
    centroids = []
    within = []
    for cls in classes:
        cls_states = states[labels == cls]
        centroid = np.mean(cls_states, axis=0)
        centroids.append(centroid)
        within.append(np.mean(np.sum((cls_states - centroid) ** 2, axis=1)))
    centroids_arr = np.asarray(centroids)
    between = 0.0
    n_pairs = 0
    for i in range(classes.size):
        for j in range(i + 1, classes.size):
            between += float(np.sum((centroids_arr[i] - centroids_arr[j]) ** 2))
            n_pairs += 1
    return (between / max(n_pairs, 1)) / (float(np.mean(within)) + 1e-9)


def load_lead_weights() -> np.ndarray:
    if SEARCH_RESULTS.exists():
        data = json.loads(SEARCH_RESULTS.read_text(encoding="utf-8"))
        return np.asarray(data["search"]["best_weights"], dtype=np.float64)
    return base.HAND_SET_WEIGHTS.copy()


def make_binding_reservoir(seed: int, cfg: base.Config, spec: TaskSpec, dev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 510_000)
    n = cfg.n_neurons
    k = cfg.n_classes
    x = dev["position"]
    sample = dev["sample_morphogen"]
    distractor = dev["distractor_morphogen"]

    distance = np.abs(x[:, None] - x[None, :])
    local_mask = np.exp(-(distance / 0.48) ** 2)
    w_rec = rng.normal(0.0, 1.0, size=(n, n)) * local_mask
    np.fill_diagonal(w_rec, 0.0)
    w_rec *= cfg.recurrent_radius / max(base.spectral_radius(w_rec), 1e-9)

    # key, value, query-key, distractor channels
    n_inputs = 4 * k
    w_in = rng.normal(0.0, 0.12, size=(n, n_inputs))
    key_vecs = rng.normal(0.0, 1.0, size=(k, n))
    value_vecs = rng.normal(0.0, 1.0, size=(k, n))
    query_vecs = rng.normal(0.0, 1.0, size=(k, n))
    distractor_vecs = rng.normal(0.0, 1.0, size=(k, n))
    for vecs in (key_vecs, value_vecs, query_vecs, distractor_vecs):
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9

    for cls in range(k):
        w_in[:, cls] += spec.input_scale * sample * key_vecs[cls] * math.sqrt(n)
        w_in[:, k + cls] += spec.value_scale * sample * value_vecs[cls] * math.sqrt(n)
        w_in[:, 2 * k + cls] += spec.query_scale * sample * query_vecs[cls] * math.sqrt(n)
        w_in[:, 3 * k + cls] += spec.distractor_scale * distractor * distractor_vecs[cls] * math.sqrt(n)
    bias = 0.025 * rng.normal(0.0, 1.0, size=n)
    return {"w_rec": w_rec, "w_in": w_in, "bias": bias}


def make_query_key_trials(seed: int, n_trials: int, cfg: base.Config, spec: TaskSpec) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = cfg.n_classes
    cue_steps = spec.n_items * (1 + spec.pair_gap)
    t_steps = cue_steps + spec.delay_steps + 1
    n_inputs = 4 * k
    inputs = rng.normal(0.0, cfg.input_noise, size=(n_trials, t_steps, n_inputs))
    labels = np.zeros(n_trials, dtype=np.int64)

    for i in range(n_trials):
        keys = rng.choice(k, size=spec.n_items, replace=False)
        values = rng.choice(k, size=spec.n_items, replace=True)
        query_index = int(rng.integers(0, spec.n_items))
        for item_idx, (key, value) in enumerate(zip(keys, values, strict=True)):
            t = item_idx * (1 + spec.pair_gap)
            inputs[i, t, key] += 1.0
            inputs[i, t, k + value] += 1.0
            for gap in range(1, spec.pair_gap + 1):
                if rng.random() < 0.35:
                    d = int(rng.integers(0, k))
                    inputs[i, t + gap, 3 * k + d] += 0.65
        for t in range(cue_steps, cue_steps + spec.delay_steps):
            if rng.random() < spec.distractor_prob:
                d = int(rng.integers(0, k))
                inputs[i, t, 3 * k + d] += 1.0
        query_key = int(keys[query_index])
        inputs[i, -1, 2 * k + query_key] += 1.0
        labels[i] = int(values[query_index])
    return inputs.astype(np.float64), labels


def make_delayed_match_trials(seed: int, n_trials: int, cfg: base.Config, spec: TaskSpec) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = cfg.n_classes
    t_steps = 2 + spec.delay_steps + 1
    n_inputs = 4 * k
    inputs = rng.normal(0.0, cfg.input_noise, size=(n_trials, t_steps, n_inputs))
    labels = np.zeros(n_trials, dtype=np.int64)
    for i in range(n_trials):
        sample = int(rng.integers(0, k))
        is_match = bool(rng.integers(0, 2))
        probe = sample if is_match else int((sample + rng.integers(1, k)) % k)
        inputs[i, 0, sample] += 1.0
        for t in range(1, spec.delay_steps + 1):
            if rng.random() < spec.distractor_prob:
                d = int(rng.integers(0, k))
                inputs[i, t, 3 * k + d] += 1.0
        inputs[i, -1, 2 * k + probe] += 1.0
        labels[i] = int(is_match)
    return inputs.astype(np.float64), labels


def make_trials(seed: int, n_trials: int, cfg: base.Config, spec: TaskSpec) -> tuple[np.ndarray, np.ndarray]:
    if spec.kind == "query_key":
        return make_query_key_trials(seed, n_trials, cfg, spec)
    if spec.kind == "delayed_match":
        return make_delayed_match_trials(seed, n_trials, cfg, spec)
    raise ValueError(f"unknown task kind {spec.kind!r}")


def make_bundles(seeds: tuple[int, ...], cfg: base.Config, spec: TaskSpec, test_trials: int) -> list[BindingBundle]:
    dev = base.make_development(cfg.n_neurons)
    bundles = []
    for seed in seeds:
        train_inputs, train_labels = make_trials(seed + 610_000, spec.train_trials, cfg, spec)
        test_inputs, test_labels = make_trials(seed + 620_000, test_trials, cfg, spec)
        bundles.append(
            BindingBundle(
                seed=seed,
                train_inputs=train_inputs,
                train_labels=train_labels,
                test_inputs=test_inputs,
                test_labels=test_labels,
                reservoir=make_binding_reservoir(seed, cfg, spec, dev),
            )
        )
    return bundles


def simulate_trace_only(inputs: np.ndarray, reservoir: dict[str, np.ndarray], gates: np.ndarray, cfg: base.Config) -> dict[str, np.ndarray]:
    batch, t_steps, _ = inputs.shape
    n = cfg.n_neurons
    h = np.zeros((batch, n), dtype=np.float64)
    trace = np.zeros((batch, n), dtype=np.float64)
    states = np.zeros((batch, t_steps, n), dtype=np.float64)
    w_rec = reservoir["w_rec"]
    w_in = reservoir["w_in"]
    bias = reservoir["bias"]
    for t in range(t_steps):
        h_new = np.tanh(h @ w_rec.T + cfg.trace_gain * trace + inputs[:, t, :] @ w_in.T + bias)
        h = (1.0 - cfg.leak) * h + cfg.leak * h_new
        states[:, t, :] = h
        trace = cfg.fast_decay * trace + cfg.trace_lr * h * gates
    return {
        "readout_state": states[:, -1, :],
        "prequery_state": states[:, -2, :] if t_steps > 1 else states[:, -1, :],
        "early_state": states[:, 1, :] if t_steps > 1 else states[:, 0, :],
        "fast_energy": np.zeros(t_steps, dtype=np.float64),
    }


def evaluate_gate(
    gates: np.ndarray,
    bundles: list[BindingBundle],
    cfg: base.Config,
    *,
    mechanism: str,
    include_dynamics: bool = True,
) -> dict[str, float]:
    simulator = base.simulate if mechanism == "full" else simulate_trace_only
    accuracies = []
    separations = []
    retentions = []
    energies = []
    for bundle in bundles:
        train = simulator(bundle.train_inputs, bundle.reservoir, gates, cfg)
        test = simulator(bundle.test_inputs, bundle.reservoir, gates, cfg)
        accuracies.append(readout_accuracy(train, bundle.train_labels, test, bundle.test_labels))
        if include_dynamics:
            separations.append(observed_class_separation(test["prequery_state"], bundle.test_labels))
            retentions.append(base.cosine_retention(test["early_state"], test["prequery_state"]))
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


def search_fitness(weights: np.ndarray, bundles: list[BindingBundle], cfg: base.Config, dev: dict[str, np.ndarray]) -> float:
    gates = base.gates_from_weights(dev["features"], weights)
    full = evaluate_gate(gates, bundles, cfg, mechanism="full", include_dynamics=True)
    homogeneous = evaluate_gate(np.full_like(gates, float(np.mean(gates))), bundles, cfg, mechanism="full", include_dynamics=False)
    shuffled = gates.copy()
    np.random.default_rng(880_000).shuffle(shuffled)
    shuffled_metrics = evaluate_gate(shuffled, bundles, cfg, mechanism="full", include_dynamics=False)
    trace = evaluate_gate(gates, bundles, cfg, mechanism="trace", include_dynamics=False)
    best_control = max(homogeneous["accuracy_mean"], shuffled_metrics["accuracy_mean"])
    mean_gate = float(np.mean(gates))
    std_gate = float(np.std(gates))
    boundary_penalty = max(0.0, 0.08 - mean_gate) + max(0.0, mean_gate - 0.82)
    variance_penalty = max(0.0, 0.10 - std_gate)
    weight_penalty = 0.0005 * float(np.mean(np.square(weights)))
    return (
        full["accuracy_mean"]
        + 0.035 * math.tanh(full["separation_mean"] / 2.0)
        + 0.45 * (full["accuracy_mean"] - best_control)
        + 0.25 * (full["accuracy_mean"] - trace["accuracy_mean"])
        - 0.25 * boundary_penalty
        - 0.30 * variance_penalty
        - weight_penalty
    )


def run_search(
    bundles: list[BindingBundle],
    cfg: base.Config,
    dev: dict[str, np.ndarray],
    lead_weights: np.ndarray,
    seed: int,
    candidates: int,
    generations: int,
    population: int,
) -> dict:
    rng = np.random.default_rng(seed)
    seeded = [
        np.zeros(4),
        base.HAND_SET_WEIGHTS.copy(),
        lead_weights.copy(),
        np.asarray([-1.0, 3.5, -3.5, 0.0], dtype=np.float64),
        np.asarray([-0.4, 4.5, -1.5, 0.0], dtype=np.float64),
    ]
    scored = []
    best_weights = seeded[0].copy()
    best_fitness = -1e9
    eval_count = 0
    while len(seeded) < candidates:
        seeded.append(rng.normal(0.0, cfg.initial_sigma, size=4))
    for candidate in seeded:
        fitness = search_fitness(candidate, bundles, cfg, dev)
        eval_count += 1
        scored.append((fitness, candidate.copy()))
        if fitness > best_fitness:
            best_fitness = fitness
            best_weights = candidate.copy()
    scored.sort(key=lambda item: item[0], reverse=True)
    trace = [{"stage": "random", "eval": eval_count, "fitness": float(best_fitness), "weights": best_weights.tolist()}]

    elite_n = max(2, int(round(population * cfg.elite_fraction)))
    mean = np.mean([w for _, w in scored[:elite_n]], axis=0)
    sigma = np.full(4, cfg.initial_sigma * 0.70)
    for generation in range(generations):
        gen_scored = []
        population_weights = rng.normal(mean, sigma, size=(population, 4))
        population_weights[0] = best_weights
        for candidate in population_weights:
            candidate = np.clip(candidate, -8.0, 8.0)
            fitness = search_fitness(candidate, bundles, cfg, dev)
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
                "fitness": float(best_fitness),
                "weights": best_weights.tolist(),
                "sigma": sigma.tolist(),
            }
        )
    return {
        "search_seed": seed,
        "evaluations": eval_count,
        "best_fitness": float(best_fitness),
        "best_weights": best_weights.tolist(),
        "trace": trace,
    }


def per_seed_conditions(
    searched_weights: np.ndarray,
    lead_weights: np.ndarray,
    bundles: list[BindingBundle],
    cfg: base.Config,
    dev: dict[str, np.ndarray],
) -> tuple[list[dict], dict]:
    expression = base.gates_from_weights(dev["features"], searched_weights)
    fixed = base.gates_from_weights(dev["features"], lead_weights)
    homogeneous = np.full_like(expression, float(np.mean(expression)))
    no_plasticity = np.zeros_like(expression)

    per_seed = []
    for bundle in bundles:
        shuffled = expression.copy()
        np.random.default_rng(bundle.seed + 700_000).shuffle(shuffled)
        gates_by_condition = {
            "expression_fixed_full": (fixed, "full"),
            "expression_searched_full": (expression, "full"),
            "homogeneous_full": (homogeneous, "full"),
            "shuffled_full": (shuffled, "full"),
            "no_plasticity_full": (no_plasticity, "full"),
            "expression_searched_trace_only": (expression, "trace"),
            "homogeneous_trace_only": (homogeneous, "trace"),
            "no_plasticity_trace_only": (no_plasticity, "trace"),
        }
        row = {"seed": bundle.seed, "conditions": {}}
        for condition, (gates, mechanism) in gates_by_condition.items():
            simulator = base.simulate if mechanism == "full" else simulate_trace_only
            train = simulator(bundle.train_inputs, bundle.reservoir, gates, cfg)
            test = simulator(bundle.test_inputs, bundle.reservoir, gates, cfg)
            row["conditions"][condition] = {
                "readout_accuracy": readout_accuracy(train, bundle.train_labels, test, bundle.test_labels),
                "prequery_class_separation": observed_class_separation(test["prequery_state"], bundle.test_labels),
                "cue_to_prequery_cosine_retention": base.cosine_retention(test["early_state"], test["prequery_state"]),
                "final_fast_weight_energy": float(test["fast_energy"][-1]),
                "gate_mean": float(np.mean(gates)),
                "gate_std": float(np.std(gates)),
            }
        per_seed.append(row)

    aggregate = {}
    for condition in CONDITIONS:
        aggregate[condition] = {}
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
            "gate_mean",
            "gate_std",
        ):
            aggregate[condition][metric] = summarize([row["conditions"][condition][metric] for row in per_seed])
    return per_seed, aggregate


def paired_mean(per_seed: list[dict], a: str, b: str, metric: str = "readout_accuracy") -> float:
    return float(
        np.mean([row["conditions"][a][metric] - row["conditions"][b][metric] for row in per_seed])
    )


def gate_summary(gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "gate_mean": float(np.mean(gates)),
        "gate_std": float(np.std(gates)),
        "gate_min": float(np.min(gates)),
        "gate_max": float(np.max(gates)),
        "corr_sample": safe_corr(gates, dev["sample_morphogen"]),
        "corr_distractor": safe_corr(gates, dev["distractor_morphogen"]),
        "corr_sinusoidal": safe_corr(gates, dev["sinusoidal_expression"]),
    }


def classify_task(aggregate: dict, per_seed: list[dict]) -> tuple[str, str]:
    expr = aggregate["expression_searched_full"]["readout_accuracy"]["mean"]
    fixed = aggregate["expression_fixed_full"]["readout_accuracy"]["mean"]
    hom = aggregate["homogeneous_full"]["readout_accuracy"]["mean"]
    shuf = aggregate["shuffled_full"]["readout_accuracy"]["mean"]
    no_plastic = aggregate["no_plasticity_full"]["readout_accuracy"]["mean"]
    trace = aggregate["expression_searched_trace_only"]["readout_accuracy"]["mean"]
    best_control = max(hom, shuf, no_plastic)
    expr_delta = expr - best_control
    trace_delta = expr - trace
    if expr >= 0.95 and best_control >= 0.95:
        return "saturated", "All conditions are near ceiling; no developmental-plasticity-specific conclusion."
    if expr_delta >= 0.04 and trace_delta >= 0.03:
        return "positive_full_binding", "Expression-gated full plasticity beats spatial controls and trace-only on the paired validation seeds."
    if expr_delta >= 0.04:
        return "positive_gate_not_mechanism_specific", "Expression gates beat spatial controls, but trace-only is too close to claim the full mechanism matters."
    if max(expr, fixed) <= max(0.35, best_control + 0.02):
        return "failure_or_control_match", "The binding task did not show a clear expression-gate advantage."
    return "mixed", "There is some signal, but it is below the clear positive threshold."


def task_specs() -> list[TaskSpec]:
    return [
        TaskSpec(
            name="query_key_two_item",
            description="Two key-value pairs are shown, then one key is queried and the readout must report its paired value.",
            kind="query_key",
            n_items=2,
            delay_steps=24,
            distractor_prob=0.95,
            distractor_scale=2.20,
            input_scale=1.15,
            value_scale=1.15,
            query_scale=0.55,
            train_trials=56,
        ),
        TaskSpec(
            name="query_key_three_item",
            description="Three key-value pairs are shown before a queried key selects the target value.",
            kind="query_key",
            n_items=3,
            delay_steps=20,
            distractor_prob=0.90,
            distractor_scale=1.90,
            input_scale=1.05,
            value_scale=1.05,
            query_scale=0.50,
            train_trials=72,
        ),
        TaskSpec(
            name="delayed_match_nonmatch",
            description="A sample cue is followed by a delayed probe; the readout reports match versus nonmatch.",
            kind="delayed_match",
            n_items=1,
            delay_steps=28,
            distractor_prob=0.90,
            distractor_scale=1.85,
            input_scale=1.30,
            value_scale=1.00,
            query_scale=0.80,
            train_trials=48,
        ),
    ]


def evaluate_task(spec: TaskSpec, cfg: base.Config, args: argparse.Namespace, index: int, lead_weights: np.ndarray) -> dict:
    dev = base.make_development(cfg.n_neurons)
    search_bundles = make_bundles(cfg.search_seeds, cfg, spec, spec.search_test_trials)
    search = run_search(
        search_bundles,
        cfg,
        dev,
        lead_weights,
        args.search_seed + index * 101,
        args.search_random_candidates,
        args.search_generations,
        args.search_population,
    )
    searched_weights = np.asarray(search["best_weights"], dtype=np.float64)
    validation_bundles = make_bundles(cfg.validation_seeds, cfg, spec, spec.test_trials)
    per_seed, aggregate = per_seed_conditions(searched_weights, lead_weights, validation_bundles, cfg, dev)
    expression_gates = base.gates_from_weights(dev["features"], searched_weights)
    fixed_gates = base.gates_from_weights(dev["features"], lead_weights)
    classification, interpretation = classify_task(aggregate, per_seed)
    best_control = max(
        aggregate["homogeneous_full"]["readout_accuracy"]["mean"],
        aggregate["shuffled_full"]["readout_accuracy"]["mean"],
        aggregate["no_plasticity_full"]["readout_accuracy"]["mean"],
    )
    return {
        "name": spec.name,
        "description": spec.description,
        "spec": asdict(spec),
        "classification": classification,
        "interpretation": interpretation,
        "search": search,
        "lead_weights": lead_weights.tolist(),
        "searched_weights": searched_weights.tolist(),
        "searched_gate_summary": gate_summary(expression_gates, dev),
        "fixed_gate_summary": gate_summary(fixed_gates, dev),
        "paired_deltas": {
            "expression_minus_best_full_control": float(aggregate["expression_searched_full"]["readout_accuracy"]["mean"] - best_control),
            "expression_minus_homogeneous_full": paired_mean(per_seed, "expression_searched_full", "homogeneous_full"),
            "expression_minus_shuffled_full": paired_mean(per_seed, "expression_searched_full", "shuffled_full"),
            "expression_minus_no_plasticity_full": paired_mean(per_seed, "expression_searched_full", "no_plasticity_full"),
            "expression_minus_trace_only": paired_mean(per_seed, "expression_searched_full", "expression_searched_trace_only"),
            "fixed_minus_best_full_control": float(aggregate["expression_fixed_full"]["readout_accuracy"]["mean"] - best_control),
        },
        "aggregate": aggregate,
        "per_seed": per_seed,
    }


def write_csvs(payload: dict) -> None:
    with (RESULTS / "task_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task",
                "classification",
                "expression_acc",
                "fixed_acc",
                "homogeneous_acc",
                "shuffled_acc",
                "no_plasticity_acc",
                "trace_only_acc",
                "best_full_control_acc",
                "expression_delta_vs_best_full_control",
                "expression_delta_vs_trace_only",
                "searched_corr_sample",
                "searched_corr_distractor",
            ],
        )
        writer.writeheader()
        for task in payload["tasks"]:
            agg = task["aggregate"]
            best_control = max(
                agg["homogeneous_full"]["readout_accuracy"]["mean"],
                agg["shuffled_full"]["readout_accuracy"]["mean"],
                agg["no_plasticity_full"]["readout_accuracy"]["mean"],
            )
            writer.writerow(
                {
                    "task": task["name"],
                    "classification": task["classification"],
                    "expression_acc": agg["expression_searched_full"]["readout_accuracy"]["mean"],
                    "fixed_acc": agg["expression_fixed_full"]["readout_accuracy"]["mean"],
                    "homogeneous_acc": agg["homogeneous_full"]["readout_accuracy"]["mean"],
                    "shuffled_acc": agg["shuffled_full"]["readout_accuracy"]["mean"],
                    "no_plasticity_acc": agg["no_plasticity_full"]["readout_accuracy"]["mean"],
                    "trace_only_acc": agg["expression_searched_trace_only"]["readout_accuracy"]["mean"],
                    "best_full_control_acc": best_control,
                    "expression_delta_vs_best_full_control": task["paired_deltas"]["expression_minus_best_full_control"],
                    "expression_delta_vs_trace_only": task["paired_deltas"]["expression_minus_trace_only"],
                    "searched_corr_sample": task["searched_gate_summary"]["corr_sample"],
                    "searched_corr_distractor": task["searched_gate_summary"]["corr_distractor"],
                }
            )

    with (RESULTS / "condition_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task",
                "condition",
                "accuracy_mean",
                "accuracy_std",
                "separation_mean",
                "retention_mean",
                "fast_energy_mean",
                "gate_mean",
                "gate_std",
            ],
        )
        writer.writeheader()
        for task in payload["tasks"]:
            for condition in CONDITIONS:
                metrics = task["aggregate"][condition]
                writer.writerow(
                    {
                        "task": task["name"],
                        "condition": condition,
                        "accuracy_mean": metrics["readout_accuracy"]["mean"],
                        "accuracy_std": metrics["readout_accuracy"]["std"],
                        "separation_mean": metrics["prequery_class_separation"]["mean"],
                        "retention_mean": metrics["cue_to_prequery_cosine_retention"]["mean"],
                        "fast_energy_mean": metrics["final_fast_weight_energy"]["mean"],
                        "gate_mean": metrics["gate_mean"]["mean"],
                        "gate_std": metrics["gate_std"]["mean"],
                    }
                )


def write_markdown(payload: dict) -> None:
    lines = [
        "# Phase 2 Constructive Binding Tasks",
        "",
        "Purpose: look for a stronger extension where developmental plasticity matters beyond simple single-cue memory. The sweep tries compact associative/query tasks and reports both positive and failed cases.",
        "",
        "## Setup",
        "",
        f"- Feature rule: `{', '.join(base.FEATURE_NAMES)}`.",
        f"- Validation seeds per task: {len(payload['config']['validation_seeds'])}; search seeds: {len(payload['config']['search_seeds'])}.",
        f"- Search budget per task: {payload['args']['search_random_candidates']} random candidates, {payload['args']['search_generations']} ES generations, population {payload['args']['search_population']}.",
        "- Controls: expression fixed, expression re-searched, homogeneous mean, shuffled expression gates, no plasticity, and trace-only variants.",
        "",
        "## Summary",
        "",
        "| Task | Expr full | Fixed full | Best full control | Trace-only | Expr-control | Expr-trace | Gate sample corr | Gate distractor corr | Classification |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for task in payload["tasks"]:
        agg = task["aggregate"]
        best_control = max(
            agg["homogeneous_full"]["readout_accuracy"]["mean"],
            agg["shuffled_full"]["readout_accuracy"]["mean"],
            agg["no_plasticity_full"]["readout_accuracy"]["mean"],
        )
        lines.append(
            f"| `{task['name']}` | "
            f"{agg['expression_searched_full']['readout_accuracy']['mean']:.3f} | "
            f"{agg['expression_fixed_full']['readout_accuracy']['mean']:.3f} | "
            f"{best_control:.3f} | "
            f"{agg['expression_searched_trace_only']['readout_accuracy']['mean']:.3f} | "
            f"{task['paired_deltas']['expression_minus_best_full_control']:+.3f} | "
            f"{task['paired_deltas']['expression_minus_trace_only']:+.3f} | "
            f"{task['searched_gate_summary']['corr_sample']:+.3f} | "
            f"{task['searched_gate_summary']['corr_distractor']:+.3f} | "
            f"{task['classification']} |"
        )

    lines.extend(["", "## Task Notes", ""])
    for task in payload["tasks"]:
        lines.append(f"- `{task['name']}`: {task['interpretation']} {task['description']}")

    positives = [task for task in payload["tasks"] if task["classification"].startswith("positive")]
    failures = [task for task in payload["tasks"] if "failure" in task["classification"]]
    saturated = [task for task in payload["tasks"] if task["classification"] == "saturated"]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
        ]
    )
    if positives:
        best = max(
            positives,
            key=lambda task: task["paired_deltas"]["expression_minus_best_full_control"]
            + task["paired_deltas"]["expression_minus_trace_only"],
        )
        lines.append(
            f"Strongest candidate: `{best['name']}`. It has expression-full accuracy "
            f"{best['aggregate']['expression_searched_full']['readout_accuracy']['mean']:.3f}, "
            f"a {best['paired_deltas']['expression_minus_best_full_control']:+.3f} delta over the best full-control gate, "
            f"and a {best['paired_deltas']['expression_minus_trace_only']:+.3f} delta over trace-only."
        )
    else:
        lines.append("No task met the clear positive threshold of expression-full beating both spatial controls and trace-only.")
    if failures:
        lines.append("Failures/control matches: " + ", ".join(f"`{task['name']}`" for task in failures) + ".")
    if saturated:
        lines.append("Saturated tasks: " + ", ".join(f"`{task['name']}`" for task in saturated) + ".")
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `results/binding_task_results.json`: full raw JSON with per-seed metrics and search traces.",
            "- `results/task_summary.csv`: one row per task.",
            "- `results/condition_metrics.csv`: one row per task/condition aggregate.",
            "",
            f"Runtime: {payload['runtime_seconds']:.2f} seconds.",
        ]
    )
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_suite(args: argparse.Namespace) -> dict:
    start = time.perf_counter()
    cfg = replace(
        base.Config(),
        validation_seeds=tuple(range(args.validation_seeds)),
        search_seeds=tuple(range(args.search_seeds)),
        test_trials=args.test_trials,
        search_test_trials=args.search_test_trials,
        train_trials=args.train_trials,
        input_noise=args.input_noise,
        ridge_l2=args.ridge_l2,
        search_random_candidates=args.search_random_candidates,
        search_generations=args.search_generations,
        search_population=args.search_population,
    )
    lead_weights = load_lead_weights()
    tasks = []
    for index, spec in enumerate(task_specs()):
        if args.only and spec.name not in args.only:
            continue
        if args.quick:
            spec = replace(spec, train_trials=min(spec.train_trials, 36), search_test_trials=80, test_trials=160)
        tasks.append(evaluate_task(spec, cfg, args, index, lead_weights))
    return {
        "config": asdict(cfg),
        "args": vars(args),
        "lead_weights": lead_weights.tolist(),
        "tasks": tasks,
        "runtime_seconds": time.perf_counter() - start,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-seed", type=int, default=20260524)
    parser.add_argument("--validation-seeds", type=int, default=6)
    parser.add_argument("--search-seeds", type=int, default=3)
    parser.add_argument("--train-trials", type=int, default=48)
    parser.add_argument("--test-trials", type=int, default=320)
    parser.add_argument("--search-test-trials", type=int, default=160)
    parser.add_argument("--search-random-candidates", type=int, default=18)
    parser.add_argument("--search-generations", type=int, default=2)
    parser.add_argument("--search-population", type=int, default=10)
    parser.add_argument("--input-noise", type=float, default=0.055)
    parser.add_argument("--ridge-l2", type=float, default=0.20)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = run_suite(args)
    (RESULTS / "binding_task_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_csvs(payload)
    write_markdown(payload)
    print(f"wrote {RESULTS / 'binding_task_results.json'} and {OUT / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
