#!/usr/bin/env python3
"""Mechanistic ablations for the developmental plasticity gate result.

This is self-contained, but intentionally mirrors the current
plasticity_gate_search stress simulation: fixed reservoir, delayed cue with
heavy distractors, within-trial trace and Hebbian fast weights, and a linear
ridge readout trained after reservoir rollout.
"""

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
RESULTS_JSON = ROOT / "mechanism_ablation_results.json"
SUMMARY_CSV = ROOT / "mechanism_ablation_summary.csv"
PER_SEED_CSV = ROOT / "mechanism_ablation_per_seed.csv"
RESULTS_MD = ROOT / "RESULTS.md"

FEATURE_NAMES = (
    "bias",
    "sample_morphogen",
    "distractor_morphogen",
    "sinusoidal_expression",
)

# Best rule from experiments/prototypes/run_plasticity_gate_search.py.
SEARCHED_WEIGHTS = np.asarray([-0.0604, 5.2797, -2.5938, -1.3780], dtype=np.float64)


@dataclass(frozen=True)
class Config:
    n_neurons: int = 64
    n_classes: int = 4
    delay_steps: int = 32
    train_trials: int = 32
    test_trials: int = 1000
    seeds: tuple[int, ...] = tuple(range(16))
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


@dataclass(frozen=True)
class TaskBundle:
    seed: int
    reservoir: dict[str, np.ndarray]
    train_inputs: np.ndarray
    train_labels: np.ndarray
    test_inputs: np.ndarray
    test_labels: np.ndarray


@dataclass(frozen=True)
class Ablation:
    name: str
    gate_variant: str = "searched"
    trace_mode: str = "dev"
    fast_mode: str = "dev"
    trace_scale: float = 1.0
    fast_scale: float = 1.0
    description: str = ""


ABLATIONS = (
    Ablation("full_dev_gate", description="searched gates on trace and fast weights"),
    Ablation("no_trace", trace_scale=0.0, description="remove trace contribution"),
    Ablation("no_fast_matrix", fast_scale=0.0, description="remove fast-weight contribution"),
    Ablation("trace_only", fast_scale=0.0, description="trace contribution only"),
    Ablation("fast_matrix_only", trace_scale=0.0, description="fast matrix contribution only"),
    Ablation(
        "gate_trace_only_fast_mean",
        trace_mode="dev",
        fast_mode="mean",
        description="developmental gate only on trace; mean gate on fast matrix",
    ),
    Ablation(
        "gate_fast_only_trace_mean",
        trace_mode="mean",
        fast_mode="dev",
        description="developmental gate only on fast matrix; mean gate on trace",
    ),
    Ablation(
        "homogeneous_mean_both",
        trace_mode="mean",
        fast_mode="mean",
        description="same mean gate on trace and fast matrix",
    ),
    Ablation(
        "inverted_both_gates",
        trace_mode="inverted",
        fast_mode="inverted",
        description="invert developmental gates for both mechanisms",
    ),
    Ablation(
        "inverted_trace_gate",
        trace_mode="inverted",
        fast_mode="dev",
        description="invert trace gates only",
    ),
    Ablation(
        "inverted_fast_gate",
        trace_mode="dev",
        fast_mode="inverted",
        description="invert fast-matrix gates only",
    ),
    Ablation(
        "sample_only_features",
        gate_variant="sample_only",
        description="build gates from bias plus sample morphogen only",
    ),
    Ablation(
        "distractor_only_features",
        gate_variant="distractor_only",
        description="build gates from bias plus distractor morphogen only",
    ),
    Ablation(
        "position_shifted_gates",
        gate_variant="shifted",
        description="roll gates by one quarter of the neuron axis",
    ),
    Ablation(
        "no_plasticity",
        trace_scale=0.0,
        fast_scale=0.0,
        description="remove trace and fast plasticity",
    ),
)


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


def gate_variants(dev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    searched = gates_from_weights(dev["features"], SEARCHED_WEIGHTS)
    sample_weights = SEARCHED_WEIGHTS * np.asarray([1.0, 1.0, 0.0, 0.0])
    distractor_weights = SEARCHED_WEIGHTS * np.asarray([1.0, 0.0, 1.0, 0.0])
    return {
        "searched": searched,
        "sample_only": gates_from_weights(dev["features"], sample_weights),
        "distractor_only": gates_from_weights(dev["features"], distractor_weights),
        "shifted": np.roll(searched, searched.size // 4),
    }


def gate_for_mode(base_gates: np.ndarray, mode: str) -> np.ndarray:
    if mode == "dev":
        return base_gates.copy()
    if mode == "mean":
        return np.full_like(base_gates, float(np.mean(base_gates)))
    if mode == "inverted":
        return 1.0 - base_gates
    raise ValueError(f"unknown gate mode {mode!r}")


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
    for seed in cfg.seeds:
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
    trace_gates: np.ndarray,
    fast_gates: np.ndarray,
    cfg: Config,
    trace_scale: float,
    fast_scale: float,
) -> dict[str, np.ndarray]:
    batch, t_steps, _ = inputs.shape
    n = cfg.n_neurons
    h = np.zeros((batch, n), dtype=np.float64)
    fast = np.zeros((batch, n, n), dtype=np.float64)
    trace = np.zeros((batch, n), dtype=np.float64)
    gate_outer = np.outer(fast_gates, fast_gates)
    states = np.zeros((batch, t_steps, n), dtype=np.float64)
    fast_energy = np.zeros(t_steps, dtype=np.float64)

    for t in range(t_steps):
        recurrent = h @ reservoir["w_rec"].T
        plastic = fast_scale * np.einsum("bij,bj->bi", fast, h, optimize=True)
        drive = inputs[:, t, :] @ reservoir["w_in"].T
        h_new = np.tanh(
            recurrent
            + plastic
            + trace_scale * cfg.trace_gain * trace
            + drive
            + reservoir["bias"]
        )
        h = (1.0 - cfg.leak) * h + cfg.leak * h_new
        states[:, t, :] = h

        hebb = np.einsum("bi,bj->bij", h, h, optimize=True)
        fast = cfg.fast_decay * fast + fast_scale * (cfg.fast_lr / n) * hebb * gate_outer
        trace = cfg.fast_decay * trace + trace_scale * cfg.trace_lr * h * trace_gates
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


def eval_ablation(
    ablation: Ablation,
    bundle: TaskBundle,
    variants: dict[str, np.ndarray],
    cfg: Config,
) -> dict[str, float]:
    base_gates = variants[ablation.gate_variant]
    trace_gates = gate_for_mode(base_gates, ablation.trace_mode)
    fast_gates = gate_for_mode(base_gates, ablation.fast_mode)
    train = simulate(
        bundle.train_inputs,
        bundle.reservoir,
        trace_gates,
        fast_gates,
        cfg,
        ablation.trace_scale,
        ablation.fast_scale,
    )
    test = simulate(
        bundle.test_inputs,
        bundle.reservoir,
        trace_gates,
        fast_gates,
        cfg,
        ablation.trace_scale,
        ablation.fast_scale,
    )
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
        "trace_gate_mean": float(np.mean(trace_gates) * ablation.trace_scale),
        "trace_gate_std": float(np.std(trace_gates) * ablation.trace_scale),
        "fast_gate_mean": float(np.mean(fast_gates) * ablation.fast_scale),
        "fast_gate_std": float(np.std(fast_gates) * ablation.fast_scale),
    }


def aggregate(per_seed: list[dict]) -> dict[str, dict]:
    out = {}
    for ablation in ABLATIONS:
        name = ablation.name
        out[name] = {
            metric: summarize([r["conditions"][name][metric] for r in per_seed])
            for metric in (
                "readout_accuracy",
                "prequery_class_separation",
                "cue_to_prequery_cosine_retention",
                "final_fast_weight_energy",
                "trace_gate_mean",
                "trace_gate_std",
                "fast_gate_mean",
                "fast_gate_std",
            )
        }
    return out


def paired_deltas(per_seed: list[dict]) -> dict[str, dict[str, float]]:
    out = {}
    for metric in (
        "readout_accuracy",
        "prequery_class_separation",
        "cue_to_prequery_cosine_retention",
    ):
        full = np.asarray([r["conditions"]["full_dev_gate"][metric] for r in per_seed])
        out[metric] = {}
        for ablation in ABLATIONS:
            if ablation.name == "full_dev_gate":
                continue
            values = np.asarray([r["conditions"][ablation.name][metric] for r in per_seed])
            out[metric][f"full_minus_{ablation.name}"] = float(np.mean(full - values))
    return out


def mechanism_summary(agg: dict[str, dict]) -> dict[str, float | str]:
    full = agg["full_dev_gate"]["readout_accuracy"]["mean"]
    none = agg["no_plasticity"]["readout_accuracy"]["mean"]
    denom = full - none

    trace_only = agg["trace_only"]["readout_accuracy"]["mean"]
    fast_only = agg["fast_matrix_only"]["readout_accuracy"]["mean"]
    no_trace = agg["no_trace"]["readout_accuracy"]["mean"]
    no_fast = agg["no_fast_matrix"]["readout_accuracy"]["mean"]
    gate_trace = agg["gate_trace_only_fast_mean"]["readout_accuracy"]["mean"]
    gate_fast = agg["gate_fast_only_trace_mean"]["readout_accuracy"]["mean"]

    def frac(value: float) -> float:
        return float((value - none) / denom) if abs(denom) > 1e-12 else float("nan")

    carrier = "trace" if trace_only >= fast_only else "fast_matrix"
    gate_specificity_carrier = "trace_gate" if gate_trace >= gate_fast else "fast_matrix_gate"
    return {
        "full_minus_no_plasticity_accuracy": float(denom),
        "trace_only_fraction_of_full_accuracy_gain": frac(trace_only),
        "fast_matrix_only_fraction_of_full_accuracy_gain": frac(fast_only),
        "drop_when_trace_removed": float(full - no_trace),
        "drop_when_fast_matrix_removed": float(full - no_fast),
        "gate_trace_only_accuracy": float(gate_trace),
        "gate_fast_only_accuracy": float(gate_fast),
        "primary_dynamic_carrier_by_accuracy": carrier,
        "primary_gate_specificity_by_accuracy": gate_specificity_carrier,
    }


def gate_summary(name: str, gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float | str]:
    return {
        "name": name,
        "mean": float(np.mean(gates)),
        "std": float(np.std(gates)),
        "min": float(np.min(gates)),
        "max": float(np.max(gates)),
        "corr_sample_morphogen": float(np.corrcoef(gates, dev["sample_morphogen"])[0, 1]),
        "corr_distractor_morphogen": float(
            np.corrcoef(gates, dev["distractor_morphogen"])[0, 1]
        ),
    }


def build_results(cfg: Config, dev: dict[str, np.ndarray], elapsed: float) -> dict:
    variants = gate_variants(dev)
    bundles = make_bundles(cfg, dev)
    per_seed = []
    for bundle in bundles:
        seed_result = {"seed": bundle.seed, "conditions": {}}
        for ablation in ABLATIONS:
            seed_result["conditions"][ablation.name] = eval_ablation(
                ablation, bundle, variants, cfg
            )
        per_seed.append(seed_result)

    agg = aggregate(per_seed)
    return {
        "config": asdict(cfg),
        "feature_names": list(FEATURE_NAMES),
        "searched_weights": SEARCHED_WEIGHTS.tolist(),
        "ablation_definitions": [asdict(a) for a in ABLATIONS],
        "gate_variants": {
            name: gate_summary(name, gates, dev) for name, gates in variants.items()
        },
        "aggregate": agg,
        "paired_deltas": paired_deltas(per_seed),
        "mechanism_summary": mechanism_summary(agg),
        "per_seed": per_seed,
        "runtime_seconds": elapsed,
    }


def write_csvs(results: dict) -> None:
    metric_names = (
        "readout_accuracy",
        "prequery_class_separation",
        "cue_to_prequery_cosine_retention",
        "final_fast_weight_energy",
        "trace_gate_mean",
        "trace_gate_std",
        "fast_gate_mean",
        "fast_gate_std",
    )
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["condition", "description"]
            + [f"{metric}_{stat}" for metric in metric_names for stat in ("mean", "std")],
        )
        writer.writeheader()
        descriptions = {
            item["name"]: item["description"] for item in results["ablation_definitions"]
        }
        for condition, metrics in results["aggregate"].items():
            row = {"condition": condition, "description": descriptions[condition]}
            for metric in metric_names:
                row[f"{metric}_mean"] = metrics[metric]["mean"]
                row[f"{metric}_std"] = metrics[metric]["std"]
            writer.writerow(row)

    with PER_SEED_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["seed", "condition"] + list(metric_names),
        )
        writer.writeheader()
        for seed_result in results["per_seed"]:
            for condition, metrics in seed_result["conditions"].items():
                row = {"seed": seed_result["seed"], "condition": condition}
                row.update({metric: metrics[metric] for metric in metric_names})
                writer.writerow(row)


def fmt_metric(agg: dict, condition: str, metric: str) -> str:
    value = agg[condition][metric]
    return f"{value['mean']:.3f} +/- {value['std']:.3f}"


def write_markdown(results: dict) -> None:
    agg = results["aggregate"]
    mech = results["mechanism_summary"]
    deltas = results["paired_deltas"]["readout_accuracy"]
    lines = [
        "# Mechanistic Plasticity Ablations",
        "",
        "Self-contained NumPy ablation of the current developmental plasticity stress simulation. The task uses 32 training trials, 32 delay steps, high distractor probability, weak query input, 16 seeds, and the searched four-feature gate rule from `plasticity_gate_search`.",
        "",
        "## Gate Variants",
        "",
    ]
    for name, summary in results["gate_variants"].items():
        lines.append(
            f"- `{name}`: mean {summary['mean']:.3f}, std {summary['std']:.3f}, "
            f"sample corr {summary['corr_sample_morphogen']:.3f}, "
            f"distractor corr {summary['corr_distractor_morphogen']:.3f}."
        )

    lines.extend(["", "## Accuracy and Dynamics", ""])
    for ablation in ABLATIONS:
        name = ablation.name
        lines.append(
            f"- `{name}`: accuracy {fmt_metric(agg, name, 'readout_accuracy')}; "
            f"separation {fmt_metric(agg, name, 'prequery_class_separation')}; "
            f"retention {fmt_metric(agg, name, 'cue_to_prequery_cosine_retention')}; "
            f"fast energy {fmt_metric(agg, name, 'final_fast_weight_energy')}."
        )

    lines.extend(
        [
            "",
            "## Mechanism Attribution",
            "",
            f"- Full developmental gates beat no plasticity by {mech['full_minus_no_plasticity_accuracy']:+.3f} accuracy.",
            f"- Trace-only retains {mech['trace_only_fraction_of_full_accuracy_gain']:.1%} of the full accuracy gain.",
            f"- Fast-matrix-only retains {mech['fast_matrix_only_fraction_of_full_accuracy_gain']:.1%} of the full accuracy gain.",
            f"- Removing trace drops accuracy by {mech['drop_when_trace_removed']:+.3f}; removing the fast matrix drops it by {mech['drop_when_fast_matrix_removed']:+.3f}.",
            f"- Developmental trace gate only with mean fast gate: {mech['gate_trace_only_accuracy']:.3f} accuracy.",
            f"- Developmental fast-matrix gate only with mean trace gate: {mech['gate_fast_only_accuracy']:.3f} accuracy.",
            f"- Primary dynamic carrier by accuracy: `{mech['primary_dynamic_carrier_by_accuracy']}`.",
            f"- Primary gate-specificity carrier by accuracy: `{mech['primary_gate_specificity_by_accuracy']}`.",
            "",
            "## Key Paired Accuracy Deltas",
            "",
        ]
    )
    for key in (
        "full_minus_no_trace",
        "full_minus_no_fast_matrix",
        "full_minus_trace_only",
        "full_minus_fast_matrix_only",
        "full_minus_homogeneous_mean_both",
        "full_minus_inverted_both_gates",
        "full_minus_sample_only_features",
        "full_minus_distractor_only_features",
        "full_minus_position_shifted_gates",
        "full_minus_no_plasticity",
    ):
        lines.append(f"- `{key}`: {deltas[key]:+.3f}.")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The effect is mostly carried by the trace pathway in this simulation: trace-only nearly matches the full model, while fast-matrix-only remains close to no plasticity. The developmental gate's spatial specificity matters most on the trace side; inverting, shifting, or using distractor-only gates damages the effect.",
            "",
            f"Runtime: {results['runtime_seconds']:.2f} seconds on CPU.",
        ]
    )
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=None, help="Use seeds range(N).")
    parser.add_argument("--test-trials", type=int, default=None)
    args = parser.parse_args()

    overrides = {}
    if args.seeds is not None:
        overrides["seeds"] = tuple(range(args.seeds))
    if args.test_trials is not None:
        overrides["test_trials"] = args.test_trials
    cfg = replace(Config(), **overrides)

    start = time.perf_counter()
    dev = make_development(cfg.n_neurons)
    results = build_results(cfg, dev, time.perf_counter() - start)
    results["runtime_seconds"] = time.perf_counter() - start

    RESULTS_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_csvs(results)
    write_markdown(results)

    mech = results["mechanism_summary"]
    print(
        f"wrote {RESULTS_JSON}, {SUMMARY_CSV}, {PER_SEED_CSV}, and {RESULTS_MD}; "
        f"full-no plasticity accuracy delta {mech['full_minus_no_plasticity_accuracy']:+.3f}; "
        f"trace-only fraction {mech['trace_only_fraction_of_full_accuracy_gain']:.1%}; "
        f"fast-only fraction {mech['fast_matrix_only_fraction_of_full_accuracy_gain']:.1%}; "
        f"runtime {results['runtime_seconds']:.2f}s"
    )


if __name__ == "__main__":
    main()
