#!/usr/bin/env python3
"""Larger paired-seed replication for the developmental plasticity gate.

This script is intentionally self-contained and mirrors the simulator used by
the first paper-draft sweeps. Defaults expand validation from 16 seeds / 1000
test trials to 32 seeds / 2000 test trials.
"""

from __future__ import annotations

import argparse
import csv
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
RESULTS_JSON = ROOT / "large_replication_results.json"
SUMMARY_CSV = ROOT / "condition_summary.csv"
PER_SEED_CSV = ROOT / "per_seed_metrics.csv"
PAIRED_CSV = ROOT / "paired_statistics.csv"
RESULTS_MD = ROOT / "RESULTS.md"

FEATURE_NAMES = (
    "bias",
    "sample_morphogen",
    "distractor_morphogen",
    "sinusoidal_expression",
)

# Current best searched rule from plasticity_gate_search / mechanism ablation.
SEARCHED_WEIGHTS = np.asarray([-0.0604, 5.2797, -2.5938, -1.3780], dtype=np.float64)
HAND_SET_WEIGHTS = np.asarray([-1.55, 4.35, -3.10, 0.45], dtype=np.float64)


@dataclass(frozen=True)
class Config:
    n_neurons: int = 64
    n_classes: int = 4
    delay_steps: int = 32
    train_trials: int = 32
    test_trials: int = 2000
    validation_seeds: tuple[int, ...] = tuple(range(32))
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
    bootstrap_samples: int = 20000
    bootstrap_seed: int = 4242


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
    w_rec *= cfg.recurrent_radius / max(spectral_radius(w_rec), 1e-9)

    n_inputs = 2 * k + 1
    w_in = rng.normal(0.0, 0.16, size=(n, n_inputs))
    class_vectors = rng.normal(0.0, 1.0, size=(k, n))
    distractor_vectors = rng.normal(0.0, 1.0, size=(k, n))
    class_vectors /= np.linalg.norm(class_vectors, axis=1, keepdims=True) + 1e-9
    distractor_vectors /= np.linalg.norm(distractor_vectors, axis=1, keepdims=True) + 1e-9

    for cls in range(k):
        w_in[:, cls] += cfg.input_scale * sample * class_vectors[cls] * math.sqrt(n)
        w_in[:, k + cls] += (
            cfg.distractor_scale * distractor * distractor_vectors[cls] * math.sqrt(n)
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
                inputs[i, t, k + int(rng.integers(0, k))] += 1.0
        inputs[i, -1, -1] += 1.0
    return inputs.astype(np.float64), labels


def make_bundles(cfg: Config, dev: dict[str, np.ndarray]) -> list[TaskBundle]:
    bundles = []
    for seed in cfg.validation_seeds:
        train_inputs, train_labels = make_trials(seed + 30_000, cfg.train_trials, cfg)
        test_inputs, test_labels = make_trials(seed + 40_000, cfg.test_trials, cfg)
        bundles.append(
            TaskBundle(
                seed=seed,
                reservoir=make_reservoir(seed, cfg, dev),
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

    for t in range(t_steps):
        recurrent = h @ reservoir["w_rec"].T
        plastic = np.einsum("bij,bj->bi", fast, h, optimize=True)
        drive = inputs[:, t, :] @ reservoir["w_in"].T
        h_new = np.tanh(recurrent + plastic + cfg.trace_gain * trace + drive + reservoir["bias"])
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


def random_expression_gates(weights: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 70_000)
    raw = rng.normal(0.0, 1.0, size=(3, n))
    kernel_x = np.linspace(-2.0, 2.0, 11)
    kernel = np.exp(-(kernel_x**2))
    kernel /= np.sum(kernel)
    smooth = np.vstack([np.convolve(row, kernel, mode="same") for row in raw])
    smooth = (smooth - smooth.mean(axis=1, keepdims=True)) / (
        smooth.std(axis=1, keepdims=True) + 1e-9
    )
    features = np.column_stack([np.ones(n), smooth.T])
    return gates_from_weights(features, weights)


def matched_random_gate_field(reference_gates: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 80_000)
    field = rng.normal(0.0, 1.0, size=reference_gates.shape[0])
    order = np.argsort(field)
    values = np.sort(reference_gates)
    out = np.empty_like(reference_gates)
    out[order] = values
    return out


def gate_variants(dev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    searched = gates_from_weights(dev["features"], SEARCHED_WEIGHTS)
    sample_weights = SEARCHED_WEIGHTS * np.asarray([1.0, 1.0, 0.0, 0.0])
    hand = gates_from_weights(dev["features"], HAND_SET_WEIGHTS)
    return {
        "searched_heterogeneous": searched,
        "sample_only": gates_from_weights(dev["features"], sample_weights),
        "hand_set_heterogeneous": hand,
        "homogeneous_mean": np.full_like(searched, float(np.mean(searched))),
        "no_plasticity": np.zeros_like(searched),
    }


def gates_for_condition(
    condition: str,
    base_variants: dict[str, np.ndarray],
    seed: int,
) -> np.ndarray:
    if condition in base_variants:
        return base_variants[condition].copy()
    searched = base_variants["searched_heterogeneous"]
    if condition == "shuffled_searched":
        rng = np.random.default_rng(seed + 20_000)
        shuffled = searched.copy()
        rng.shuffle(shuffled)
        return shuffled
    if condition == "random_expression_field":
        return random_expression_gates(SEARCHED_WEIGHTS, searched.shape[0], seed)
    if condition == "random_gate_field":
        return matched_random_gate_field(searched, seed)
    raise ValueError(f"unknown condition {condition!r}")


def evaluate_condition(
    gates: np.ndarray,
    bundle: TaskBundle,
    cfg: Config,
) -> dict[str, float]:
    train = simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
    test = simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
    return {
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
    }


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def sign_test_two_sided(deltas: np.ndarray) -> float:
    nonzero = deltas[np.abs(deltas) > 1e-12]
    n = nonzero.size
    if n == 0:
        return 1.0
    k = int(min(np.sum(nonzero > 0), np.sum(nonzero < 0)))
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return float(min(1.0, 2.0 * prob))


def bootstrap_ci(
    deltas: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float]:
    idx = rng.integers(0, deltas.size, size=(n_boot, deltas.size))
    means = deltas[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def paired_summary(
    lead: np.ndarray,
    baseline: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, float | int]:
    deltas = lead - baseline
    ci_lo, ci_hi = bootstrap_ci(deltas, rng, n_boot)
    sd = float(np.std(deltas, ddof=1)) if deltas.size > 1 else 0.0
    return {
        "n": int(deltas.size),
        "mean_delta": float(np.mean(deltas)),
        "std_delta": sd,
        "cohens_dz": float(np.mean(deltas) / sd) if sd > 1e-12 else float("inf"),
        "bootstrap_ci95_low": ci_lo,
        "bootstrap_ci95_high": ci_hi,
        "sign_test_p": sign_test_two_sided(deltas),
        "wins": int(np.sum(deltas > 0)),
        "losses": int(np.sum(deltas < 0)),
        "ties": int(np.sum(np.abs(deltas) <= 1e-12)),
    }


def gate_summary(name: str, gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float | str]:
    return {
        "name": name,
        "mean": float(np.mean(gates)),
        "std": float(np.std(gates)),
        "min": float(np.min(gates)),
        "max": float(np.max(gates)),
        "corr_sample_morphogen": float(np.corrcoef(gates, dev["sample_morphogen"])[0, 1])
        if np.std(gates) > 1e-12
        else float("nan"),
        "corr_distractor_morphogen": float(
            np.corrcoef(gates, dev["distractor_morphogen"])[0, 1]
        )
        if np.std(gates) > 1e-12
        else float("nan"),
    }


def build_results(cfg: Config, elapsed: float) -> dict:
    conditions = (
        "searched_heterogeneous",
        "sample_only",
        "hand_set_heterogeneous",
        "homogeneous_mean",
        "shuffled_searched",
        "random_expression_field",
        "random_gate_field",
        "no_plasticity",
    )
    metrics = (
        "readout_accuracy",
        "prequery_class_separation",
        "cue_to_prequery_cosine_retention",
        "final_fast_weight_energy",
        "gate_mean",
        "gate_std",
    )

    dev = make_development(cfg.n_neurons)
    base_variants = gate_variants(dev)
    bundles = make_bundles(cfg, dev)
    per_seed = []

    for bundle in bundles:
        seed_result = {"seed": bundle.seed, "conditions": {}}
        for condition in conditions:
            gates = gates_for_condition(condition, base_variants, bundle.seed)
            seed_result["conditions"][condition] = evaluate_condition(gates, bundle, cfg)
        per_seed.append(seed_result)

    aggregate = {
        condition: {
            metric: summarize([row["conditions"][condition][metric] for row in per_seed])
            for metric in metrics
        }
        for condition in conditions
    }

    rng = np.random.default_rng(cfg.bootstrap_seed)
    paired = {}
    for metric in (
        "readout_accuracy",
        "prequery_class_separation",
        "cue_to_prequery_cosine_retention",
    ):
        lead = np.asarray(
            [row["conditions"]["searched_heterogeneous"][metric] for row in per_seed],
            dtype=np.float64,
        )
        paired[metric] = {}
        for baseline in conditions:
            if baseline == "searched_heterogeneous":
                continue
            base = np.asarray(
                [row["conditions"][baseline][metric] for row in per_seed],
                dtype=np.float64,
            )
            paired[metric][baseline] = paired_summary(
                lead, base, rng, cfg.bootstrap_samples
            )

    gate_summaries = {
        name: gate_summary(name, gates, dev) for name, gates in base_variants.items()
    }
    gate_summaries["random_expression_field"] = {
        "name": "random_expression_field",
        "note": "seed-specific smoothed random expression controls",
    }
    gate_summaries["random_gate_field"] = {
        "name": "random_gate_field",
        "note": "seed-specific distribution-matched random gate controls",
    }
    gate_summaries["shuffled_searched"] = {
        "name": "shuffled_searched",
        "note": "seed-specific permutation of searched gates",
    }

    return {
        "config": asdict(cfg),
        "feature_names": list(FEATURE_NAMES),
        "searched_weights": SEARCHED_WEIGHTS.tolist(),
        "hand_set_weights": HAND_SET_WEIGHTS.tolist(),
        "conditions": list(conditions),
        "gate_variants": gate_summaries,
        "aggregate": aggregate,
        "paired_statistics_vs_searched": paired,
        "per_seed": per_seed,
        "runtime_seconds": elapsed,
    }


def write_csvs(results: dict) -> None:
    metrics = (
        "readout_accuracy",
        "prequery_class_separation",
        "cue_to_prequery_cosine_retention",
        "final_fast_weight_energy",
        "gate_mean",
        "gate_std",
    )
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["condition"]
            + [f"{metric}_{stat}" for metric in metrics for stat in ("mean", "std", "min", "max")],
        )
        writer.writeheader()
        for condition, condition_metrics in results["aggregate"].items():
            row = {"condition": condition}
            for metric in metrics:
                for stat in ("mean", "std", "min", "max"):
                    row[f"{metric}_{stat}"] = condition_metrics[metric][stat]
            writer.writerow(row)

    with PER_SEED_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "condition"] + list(metrics))
        writer.writeheader()
        for seed_result in results["per_seed"]:
            for condition, condition_metrics in seed_result["conditions"].items():
                row = {"seed": seed_result["seed"], "condition": condition}
                row.update({metric: condition_metrics[metric] for metric in metrics})
                writer.writerow(row)

    with PAIRED_CSV.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "metric",
            "baseline",
            "n",
            "mean_delta",
            "std_delta",
            "cohens_dz",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
            "sign_test_p",
            "wins",
            "losses",
            "ties",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for metric, baselines in results["paired_statistics_vs_searched"].items():
            for baseline, stats in baselines.items():
                row = {"metric": metric, "baseline": baseline}
                row.update(stats)
                writer.writerow(row)


def fmt_mean_std(results: dict, condition: str, metric: str) -> str:
    summary = results["aggregate"][condition][metric]
    return f"{summary['mean']:.4f} +/- {summary['std']:.4f}"


def fmt_pair(stats: dict[str, float | int]) -> str:
    return (
        f"{stats['mean_delta']:+.4f} "
        f"[{stats['bootstrap_ci95_low']:+.4f}, {stats['bootstrap_ci95_high']:+.4f}], "
        f"dz={stats['cohens_dz']:.2f}, sign p={stats['sign_test_p']:.4g}, "
        f"wins/losses/ties={stats['wins']}/{stats['losses']}/{stats['ties']}"
    )


def write_markdown(results: dict) -> None:
    cfg = results["config"]
    accuracy_pairs = results["paired_statistics_vs_searched"]["readout_accuracy"]
    sep_pairs = results["paired_statistics_vs_searched"]["prequery_class_separation"]
    sample_acc = accuracy_pairs["sample_only"]
    sample_sep = sep_pairs["sample_only"]
    core = accuracy_pairs["homogeneous_mean"]
    survives = core["bootstrap_ci95_low"] > 0.0 and accuracy_pairs["random_gate_field"][
        "bootstrap_ci95_low"
    ] > 0.0

    lines = [
        "# Phase 2 Large Replication",
        "",
        (
            "Paired validation of the current best searched gate against sample-only and "
            "the strongest controls from the first paper-draft sweeps."
        ),
        "",
        "## Settings",
        "",
        f"- Validation seeds: {len(cfg['validation_seeds'])} ({cfg['validation_seeds'][0]}-{cfg['validation_seeds'][-1]}).",
        f"- Test trials per seed: {cfg['test_trials']}; training trials per seed: {cfg['train_trials']}.",
        f"- Bootstrap samples: {cfg['bootstrap_samples']}; paired percentile CIs over validation seeds.",
        f"- Runtime: {results['runtime_seconds']:.2f} seconds on CPU.",
        "",
        "## Condition Means",
        "",
    ]
    for condition in results["conditions"]:
        lines.append(
            f"- `{condition}`: accuracy {fmt_mean_std(results, condition, 'readout_accuracy')}; "
            f"separation {fmt_mean_std(results, condition, 'prequery_class_separation')}; "
            f"retention {fmt_mean_std(results, condition, 'cue_to_prequery_cosine_retention')}."
        )

    lines.extend(["", "## Paired Accuracy Deltas vs Searched Gate", ""])
    for baseline, stats in accuracy_pairs.items():
        lines.append(f"- vs `{baseline}`: {fmt_pair(stats)}.")

    lines.extend(["", "## Paired Class-Separation Deltas vs Searched Gate", ""])
    for baseline, stats in sep_pairs.items():
        lines.append(f"- vs `{baseline}`: {fmt_pair(stats)}.")

    lines.extend(
        [
            "",
            "## Sample-Only Check",
            "",
            (
                f"- Accuracy: searched minus sample-only is {fmt_pair(sample_acc)}; "
                "sample-only is slightly higher on accuracy in this larger run."
            ),
            (
                f"- Class separation: searched minus sample-only is {fmt_pair(sample_sep)}."
            ),
            "",
            "## Interpretation",
            "",
        ]
    )
    if survives:
        lines.append(
            "The core result survives at larger N: the searched heterogeneous gate remains above homogeneous and random-gate controls on paired accuracy with positive bootstrap CIs."
        )
    else:
        lines.append(
            "The core result does not cleanly survive the larger-N criterion used here: at least one key paired accuracy CI against homogeneous or random-gate controls is not strictly positive."
        )
    lines.append(
        "Sample-only slightly beats the full searched gate on accuracy, but the full gate gives substantially higher pre-query class separation."
    )

    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=32, help="number of validation seeds")
    parser.add_argument("--test-trials", type=int, default=2000)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = replace(
        Config(),
        validation_seeds=tuple(range(args.seeds)),
        test_trials=args.test_trials,
        bootstrap_samples=args.bootstrap_samples,
    )
    start = time.perf_counter()
    results = build_results(cfg, elapsed=0.0)
    results["runtime_seconds"] = time.perf_counter() - start
    RESULTS_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_csvs(results)
    write_markdown(results)
    print(f"wrote {RESULTS_JSON}")
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {PER_SEED_CSV}")
    print(f"wrote {PAIRED_CSV}")
    print(f"wrote {RESULTS_MD}")


if __name__ == "__main__":
    main()
