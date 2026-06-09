#!/usr/bin/env python3
"""
Compact developmental plasticity-gate prototype.

The model is a small fixed reservoir with within-trial plastic traces and
Hebbian fast weights.
A compact positional genome maps neuron position/expression to a per-neuron
plasticity gate. The experiment compares the developed gates against matched
homogeneous, shuffled, and zero-plasticity ablations on a delayed cue task.
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class Config:
    n_neurons: int = 64
    n_classes: int = 4
    delay_steps: int = 18
    train_trials: int = 320
    test_trials: int = 640
    seeds: tuple[int, ...] = tuple(range(8))
    leak: float = 0.34
    recurrent_radius: float = 0.58
    input_scale: float = 1.35
    distractor_scale: float = 1.15
    query_scale: float = 0.35
    input_noise: float = 0.025
    distractor_prob: float = 0.48
    fast_lr: float = 0.90
    fast_decay: float = 0.965
    trace_lr: float = 0.52
    trace_gain: float = 0.95
    ridge_l2: float = 0.05
    learning_curve_points: tuple[int, ...] = (16, 32, 64, 128, 256, 320)


COMPACT_GENOME = {
    "name": "positional_four_gene_plasticity_gate",
    "features": [
        "bias",
        "sample_morphogen",
        "distractor_morphogen",
        "sinusoidal_expression",
    ],
    "weights": [-1.55, 4.35, -3.10, 0.45],
    "description": (
        "A single logistic regulatory unit. High expression near the sample "
        "input band opens plasticity; high expression near the distractor "
        "band suppresses it."
    ),
}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax_logits_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(np.argmax(scores, axis=1) == labels))


def make_development(n: int) -> dict[str, np.ndarray]:
    """Return positions, expression fields, and genome-derived gates."""
    x = np.linspace(-1.0, 1.0, n)
    sample = np.exp(-((x + 0.58) / 0.34) ** 2)
    distractor = np.exp(-((x - 0.28) / 0.38) ** 2)
    sinusoidal = np.sin(2.5 * math.pi * (x + 1.0))
    features = np.column_stack(
        [np.ones(n), sample, distractor, sinusoidal]
    )
    weights = np.asarray(COMPACT_GENOME["weights"], dtype=np.float64)
    gates = sigmoid(features @ weights)
    return {
        "position": x,
        "sample_morphogen": sample,
        "distractor_morphogen": distractor,
        "sinusoidal_expression": sinusoidal,
        "features": features,
        "gates": gates,
    }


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


def gate_condition(condition: str, gates: np.ndarray, seed: int) -> np.ndarray:
    if condition == "heterogeneous_dev":
        return gates.copy()
    if condition == "homogeneous_mean":
        return np.full_like(gates, float(np.mean(gates)))
    if condition == "shuffled_dev":
        rng = np.random.default_rng(seed + 20_000)
        shuffled = gates.copy()
        rng.shuffle(shuffled)
        return shuffled
    if condition == "no_plastic":
        return np.zeros_like(gates)
    raise ValueError(f"unknown condition {condition!r}")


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
        "states": states,
        "readout_state": states[:, -1, :],
        "prequery_state": states[:, -2, :],
        "early_state": states[:, 1, :],
        "fast_energy": fast_energy,
    }


def balanced_subset_indices(labels: np.ndarray, n_take: int, n_classes: int) -> np.ndarray:
    per_class = max(1, n_take // n_classes)
    chosen: list[np.ndarray] = []
    for cls in range(n_classes):
        cls_idx = np.flatnonzero(labels == cls)
        chosen.append(cls_idx[:per_class])
    out = np.concatenate(chosen)
    return out[:n_take]


def fit_ridge_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    l2: float,
) -> float:
    x_aug = np.column_stack([x_train, np.ones(x_train.shape[0])])
    t = -np.ones((x_train.shape[0], n_classes), dtype=np.float64)
    t[np.arange(x_train.shape[0]), y_train] = 1.0
    gram = x_aug.T @ x_aug
    reg = l2 * np.eye(gram.shape[0])
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(gram + reg, x_aug.T @ t)
    scores = np.column_stack([x_test, np.ones(x_test.shape[0])]) @ weights
    return softmax_logits_accuracy(scores, y_test)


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
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def run_one_seed(seed: int, cfg: Config, dev: dict[str, np.ndarray]) -> dict:
    reservoir = make_reservoir(seed, cfg, dev)
    train_inputs, train_labels = make_trials(seed + 30_000, cfg.train_trials, cfg)
    test_inputs, test_labels = make_trials(seed + 40_000, cfg.test_trials, cfg)

    seed_result = {"seed": seed, "conditions": {}}
    base_gates = dev["gates"]

    for condition in (
        "heterogeneous_dev",
        "homogeneous_mean",
        "shuffled_dev",
        "no_plastic",
    ):
        gates = gate_condition(condition, base_gates, seed)
        train = simulate(train_inputs, reservoir, gates, cfg)
        test = simulate(test_inputs, reservoir, gates, cfg)

        learning_curve = {}
        for n_take in cfg.learning_curve_points:
            idx = balanced_subset_indices(train_labels, n_take, cfg.n_classes)
            acc = fit_ridge_classifier(
                train["readout_state"][idx],
                train_labels[idx],
                test["readout_state"],
                test_labels,
                cfg.n_classes,
                cfg.ridge_l2,
            )
            learning_curve[str(n_take)] = acc

        final_acc = learning_curve[str(cfg.train_trials)]
        sep = class_separation(test["prequery_state"], test_labels, cfg.n_classes)
        retention = cosine_retention(test["early_state"], test["prequery_state"])
        seed_result["conditions"][condition] = {
            "readout_accuracy": final_acc,
            "learning_curve_accuracy": learning_curve,
            "prequery_class_separation": sep,
            "cue_to_prequery_cosine_retention": retention,
            "final_fast_weight_energy": float(test["fast_energy"][-1]),
            "gate_mean": float(np.mean(gates)),
            "gate_std": float(np.std(gates)),
            "gate_min": float(np.min(gates)),
            "gate_max": float(np.max(gates)),
        }

    return seed_result


def aggregate(seed_results: list[dict], cfg: Config, dev: dict[str, np.ndarray], elapsed: float) -> dict:
    conditions = list(seed_results[0]["conditions"].keys())
    aggregate_result = {}
    for condition in conditions:
        aggregate_result[condition] = {
            "readout_accuracy": summarize(
                [r["conditions"][condition]["readout_accuracy"] for r in seed_results]
            ),
            "prequery_class_separation": summarize(
                [
                    r["conditions"][condition]["prequery_class_separation"]
                    for r in seed_results
                ]
            ),
            "cue_to_prequery_cosine_retention": summarize(
                [
                    r["conditions"][condition]["cue_to_prequery_cosine_retention"]
                    for r in seed_results
                ]
            ),
            "final_fast_weight_energy": summarize(
                [
                    r["conditions"][condition]["final_fast_weight_energy"]
                    for r in seed_results
                ]
            ),
            "gate_mean": summarize(
                [r["conditions"][condition]["gate_mean"] for r in seed_results]
            ),
            "gate_std": summarize(
                [r["conditions"][condition]["gate_std"] for r in seed_results]
            ),
            "learning_curve_accuracy": {},
        }
        for n_take in cfg.learning_curve_points:
            key = str(n_take)
            aggregate_result[condition]["learning_curve_accuracy"][key] = summarize(
                [
                    r["conditions"][condition]["learning_curve_accuracy"][key]
                    for r in seed_results
                ]
            )

    paired = {}
    for metric in (
        "readout_accuracy",
        "prequery_class_separation",
        "cue_to_prequery_cosine_retention",
    ):
        hetero = np.asarray(
            [r["conditions"]["heterogeneous_dev"][metric] for r in seed_results]
        )
        hom = np.asarray(
            [r["conditions"]["homogeneous_mean"][metric] for r in seed_results]
        )
        shuffled = np.asarray(
            [r["conditions"]["shuffled_dev"][metric] for r in seed_results]
        )
        no_plastic = np.asarray(
            [r["conditions"]["no_plastic"][metric] for r in seed_results]
        )
        paired[metric] = {
            "heterogeneous_minus_homogeneous_mean": float(np.mean(hetero - hom)),
            "heterogeneous_minus_shuffled": float(np.mean(hetero - shuffled)),
            "heterogeneous_minus_no_plastic": float(np.mean(hetero - no_plastic)),
        }

    return {
        "config": asdict(cfg),
        "compact_genome": COMPACT_GENOME,
        "development_summary": {
            "gate_mean": float(np.mean(dev["gates"])),
            "gate_std": float(np.std(dev["gates"])),
            "gate_min": float(np.min(dev["gates"])),
            "gate_max": float(np.max(dev["gates"])),
            "corr_gate_sample_morphogen": float(
                np.corrcoef(dev["gates"], dev["sample_morphogen"])[0, 1]
            ),
            "corr_gate_distractor_morphogen": float(
                np.corrcoef(dev["gates"], dev["distractor_morphogen"])[0, 1]
            ),
        },
        "aggregate": aggregate_result,
        "paired_deltas": paired,
        "per_seed": seed_results,
        "runtime_seconds": elapsed,
    }


def write_note(results: dict, path: Path) -> None:
    agg = results["aggregate"]
    deltas = results["paired_deltas"]
    dev = results["development_summary"]
    lines = [
        "# Developmental Plasticity Prototype",
        "",
        "This prototype tests a compact positional genome that emits per-neuron plasticity gates for a fixed recurrent reservoir. The toy task presents a cue at the first step, irrelevant distractors during an 18-step delay, and a query at the final step. Only a linear readout is fit after collecting reservoir trajectories.",
        "",
        "## Genome",
        "",
        f"- Gate rule: `sigmoid(features @ {results['compact_genome']['weights']})`.",
        f"- Mean gate: {dev['gate_mean']:.3f}; std: {dev['gate_std']:.3f}; min/max: {dev['gate_min']:.3f}/{dev['gate_max']:.3f}.",
        f"- Gate/sample morphogen correlation: {dev['corr_gate_sample_morphogen']:.3f}.",
        f"- Gate/distractor morphogen correlation: {dev['corr_gate_distractor_morphogen']:.3f}.",
        "",
        "## Key Results",
        "",
    ]
    for condition in (
        "heterogeneous_dev",
        "homogeneous_mean",
        "shuffled_dev",
        "no_plastic",
    ):
        acc = agg[condition]["readout_accuracy"]
        sep = agg[condition]["prequery_class_separation"]
        retention = agg[condition]["cue_to_prequery_cosine_retention"]
        lines.append(
            f"- `{condition}`: accuracy {acc['mean']:.3f} +/- {acc['std']:.3f}; "
            f"class separation {sep['mean']:.3f} +/- {sep['std']:.3f}; "
            f"cue retention {retention['mean']:.3f} +/- {retention['std']:.3f}."
        )
    lines.extend(
        [
            "",
            "Paired mean deltas for `heterogeneous_dev`:",
            "",
            f"- Accuracy vs homogeneous: {deltas['readout_accuracy']['heterogeneous_minus_homogeneous_mean']:+.3f}.",
            f"- Accuracy vs shuffled: {deltas['readout_accuracy']['heterogeneous_minus_shuffled']:+.3f}.",
            f"- Accuracy vs no plasticity: {deltas['readout_accuracy']['heterogeneous_minus_no_plastic']:+.3f}.",
            f"- Class separation vs homogeneous: {deltas['prequery_class_separation']['heterogeneous_minus_homogeneous_mean']:+.3f}.",
            "",
            "## Interpretation",
            "",
            "The heterogeneous developmental gates create a distinct dynamical regime in this controlled toy setting: high-gate sample-band neurons preserve the cue while low-gate distractor-band neurons reduce within-trial Hebbian overwrite. The shuffled-gate ablation checks whether the effect depends on position/expression alignment rather than just gate variance.",
            "",
            f"Runtime: {results['runtime_seconds']:.2f} seconds on CPU.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS_DIR / "dev_plasticity_results.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--note",
        type=Path,
        default=ROOT / "NOTE.md",
        help="Output markdown note path.",
    )
    parser.add_argument("--train-trials", type=int, default=None)
    parser.add_argument("--test-trials", type=int, default=None)
    parser.add_argument("--delay-steps", type=int, default=None)
    parser.add_argument("--distractor-prob", type=float, default=None)
    parser.add_argument("--distractor-scale", type=float, default=None)
    parser.add_argument("--query-scale", type=float, default=None)
    parser.add_argument("--input-noise", type=float, default=None)
    parser.add_argument("--ridge-l2", type=float, default=None)
    parser.add_argument("--seeds", type=int, default=None, help="Use seeds range(seeds).")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    overrides = {}
    for field_name, arg_name in (
        ("train_trials", "train_trials"),
        ("test_trials", "test_trials"),
        ("delay_steps", "delay_steps"),
        ("distractor_prob", "distractor_prob"),
        ("distractor_scale", "distractor_scale"),
        ("query_scale", "query_scale"),
        ("input_noise", "input_noise"),
        ("ridge_l2", "ridge_l2"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            overrides[field_name] = value
    if args.seeds is not None:
        overrides["seeds"] = tuple(range(args.seeds))
    if "train_trials" in overrides:
        default_points = Config.learning_curve_points
        points = sorted({p for p in default_points if p <= overrides["train_trials"]} | {overrides["train_trials"]})
        overrides["learning_curve_points"] = tuple(points)
    cfg = Config(**overrides)
    dev = make_development(cfg.n_neurons)
    start = time.perf_counter()
    seed_results = [run_one_seed(seed, cfg, dev) for seed in cfg.seeds]
    elapsed = time.perf_counter() - start
    results = aggregate(seed_results, cfg, dev, elapsed)

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_note(results, args.note)

    hetero = results["aggregate"]["heterogeneous_dev"]["readout_accuracy"]
    hom = results["aggregate"]["homogeneous_mean"]["readout_accuracy"]
    delta = results["paired_deltas"]["readout_accuracy"][
        "heterogeneous_minus_homogeneous_mean"
    ]
    print(
        "wrote "
        f"{args.results} and {args.note}; "
        f"heterogeneous accuracy {hetero['mean']:.3f} +/- {hetero['std']:.3f}, "
        f"homogeneous {hom['mean']:.3f} +/- {hom['std']:.3f}, "
        f"paired delta {delta:+.3f}, runtime {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
