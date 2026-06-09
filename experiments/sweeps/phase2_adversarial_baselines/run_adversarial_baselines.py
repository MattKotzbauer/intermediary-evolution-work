#!/usr/bin/env python3
"""Adversarial baseline sweep for the expression-derived plasticity gate."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from multiprocessing import Pool, cpu_count
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEARCH_DIR = ROOT / "experiments" / "prototypes"
SEARCH_RESULTS = SEARCH_DIR / "results" / "plasticity_gate_search_results.json"
OUT_DIR = ROOT / "results" / "sweeps" / "phase2_adversarial_baselines"
RESULTS_DIR = OUT_DIR / "results"

sys.path.insert(0, str(SEARCH_DIR))
import run_plasticity_gate_search as pg  # noqa: E402


FAMILIES = (
    "random_smooth",
    "matched_random_field",
    "coordinate_polynomial",
    "sinusoidal_only",
    "cppn_mlp",
)


def load_lead_weights() -> np.ndarray:
    if SEARCH_RESULTS.exists():
        data = json.loads(SEARCH_RESULTS.read_text(encoding="utf-8"))
        return np.asarray(data["search"]["best_weights"], dtype=np.float64)
    return pg.HAND_SET_WEIGHTS.copy()


def base_config(test_trials: int, seeds: tuple[int, ...]) -> pg.Config:
    return replace(
        pg.Config(),
        delay_steps=32,
        train_trials=32,
        test_trials=test_trials,
        validation_seeds=seeds,
        search_seeds=tuple(range(min(4, len(seeds)))),
        distractor_prob=0.85,
        distractor_scale=1.80,
        query_scale=0.15,
        input_noise=0.06,
        ridge_l2=0.20,
    )


def rescale_to_reference(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = (values - np.mean(values)) / (np.std(values) + 1e-9)
    out = np.mean(reference) + np.std(reference) * values
    return np.clip(out, 0.0, 1.0)


def smooth_noise(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=n)
    half = max(3, int(math.ceil(4.0 * sigma)))
    xs = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / max(sigma, 1e-6)) ** 2)
    kernel /= np.sum(kernel)
    smoothed = np.convolve(raw, kernel, mode="same")
    if smoothed.shape[0] != n:
        start = (smoothed.shape[0] - n) // 2
        smoothed = smoothed[start : start + n]
    return (smoothed - np.mean(smoothed)) / (np.std(smoothed) + 1e-9)


def matched_values_by_order(order_signal: np.ndarray, reference: np.ndarray) -> np.ndarray:
    order = np.argsort(order_signal)
    values = np.sort(reference)
    out = np.empty_like(reference)
    out[order] = values
    return out


def random_smooth_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = reference.shape[0]
    sigma = float(rng.uniform(2.0, 16.0))
    field = smooth_noise(rng, n, sigma)
    if rng.random() < 0.50:
        amp = float(rng.uniform(1.0, 6.5))
        bias = float(rng.uniform(-1.4, 1.4))
        gates = pg.sigmoid(bias + amp * field)
    else:
        gates = rescale_to_reference(field, reference)
    return np.clip(gates, 0.0, 1.0)


def matched_random_field_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sigma = float(rng.uniform(1.5, 18.0))
    field = smooth_noise(rng, reference.shape[0], sigma)
    return matched_values_by_order(field, reference)


def coordinate_polynomial_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = dev["position"]
    basis = np.column_stack(
        [
            np.ones_like(x),
            x,
            0.5 * (3.0 * x**2 - 1.0),
            0.5 * (5.0 * x**3 - 3.0 * x),
            (35.0 * x**4 - 30.0 * x**2 + 3.0) / 8.0,
            (63.0 * x**5 - 70.0 * x**3 + 15.0 * x) / 8.0,
        ]
    )
    degree = int(rng.integers(2, basis.shape[1] + 1))
    coeff = rng.normal(0.0, 1.0, size=degree)
    coeff[1:] *= rng.uniform(0.8, 3.5, size=degree - 1)
    signal = basis[:, :degree] @ coeff
    if rng.random() < 0.35:
        return matched_values_by_order(signal, reference)
    return rescale_to_reference(signal, reference)


def sinusoidal_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = dev["position"]
    signal = np.zeros_like(x)
    harmonics = int(rng.integers(1, 7))
    phase_scale = math.pi * (x + 1.0)
    for h in range(1, harmonics + 1):
        amp = rng.normal(0.0, 1.0) / math.sqrt(h)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        if rng.random() < 0.5:
            signal += amp * np.sin(h * phase_scale + phase)
        else:
            signal += amp * np.cos(h * phase_scale + phase)
    if rng.random() < 0.35:
        return matched_values_by_order(signal, reference)
    return rescale_to_reference(signal, reference)


def cppn_mlp_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = dev["position"]
    inputs = np.column_stack([x, np.abs(x), x * x, np.sin(math.pi * (x + 1.0))])
    hidden = int(rng.integers(4, 13))
    w1 = rng.normal(0.0, rng.uniform(0.8, 2.8), size=(inputs.shape[1], hidden))
    b1 = rng.normal(0.0, 1.0, size=hidden)
    z = inputs @ w1 + b1
    activation = rng.choice(["tanh", "sin", "mixed", "gauss"])
    if activation == "tanh":
        h = np.tanh(z)
    elif activation == "sin":
        h = np.sin(z)
    elif activation == "gauss":
        h = np.exp(-(z**2))
    else:
        h = np.concatenate([np.tanh(z[:, ::2]), np.sin(z[:, 1::2])], axis=1)
    w2 = rng.normal(0.0, rng.uniform(0.7, 2.5), size=h.shape[1])
    signal = h @ w2 + rng.normal(0.0, 0.8)
    if rng.random() < 0.35:
        return matched_values_by_order(signal, reference)
    return rescale_to_reference(signal, reference)


def make_candidate(family: str, index: int, dev: dict[str, np.ndarray], reference: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed + 100_000 * (FAMILIES.index(family) + 1) + index)
    if family == "random_smooth":
        gates = random_smooth_gate(dev, reference, rng)
    elif family == "matched_random_field":
        gates = matched_random_field_gate(dev, reference, rng)
    elif family == "coordinate_polynomial":
        gates = coordinate_polynomial_gate(dev, reference, rng)
    elif family == "sinusoidal_only":
        gates = sinusoidal_gate(dev, reference, rng)
    elif family == "cppn_mlp":
        gates = cppn_mlp_gate(dev, reference, rng)
    else:
        raise ValueError(f"unknown family {family!r}")
    return {
        "condition": f"{family}_best_of_k",
        "family": family,
        "candidate_index": index,
        "gate": gates,
    }


def evaluate_gate(
    gates: np.ndarray,
    seeds: tuple[int, ...],
    test_trials: int,
    include_dynamics: bool = False,
) -> list[dict]:
    cfg = base_config(test_trials, seeds)
    dev = pg.make_development(cfg.n_neurons)
    bundles = pg.make_bundles(seeds, cfg, dev, test_trials)
    rows = []
    for bundle in bundles:
        train = pg.simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
        test = pg.simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
        row = {
            "seed": bundle.seed,
            "readout_accuracy": pg.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg),
        }
        if include_dynamics:
            row.update(
                {
                    "prequery_class_separation": pg.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes),
                    "cue_to_prequery_cosine_retention": pg.cosine_retention(test["early_state"], test["prequery_state"]),
                    "final_fast_weight_energy": float(test["fast_energy"][-1]),
                }
            )
        rows.append(row)
    return rows


def selection_worker(args: tuple[str, int, list[float], int, tuple[int, ...], int]) -> dict:
    family, index, reference_list, candidate_seed, seeds, test_trials = args
    cfg = base_config(test_trials, seeds)
    dev = pg.make_development(cfg.n_neurons)
    reference = np.asarray(reference_list, dtype=np.float64)
    candidate = make_candidate(family, index, dev, reference, candidate_seed)
    rows = evaluate_gate(candidate["gate"], seeds, test_trials, include_dynamics=False)
    accs = [r["readout_accuracy"] for r in rows]
    gates = candidate["gate"]
    return {
        "family": family,
        "candidate_index": index,
        "selection_accuracy_mean": float(np.mean(accs)),
        "selection_accuracy_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "gate_mean": float(np.mean(gates)),
        "gate_std": float(np.std(gates)),
        "gate_min": float(np.min(gates)),
        "gate_max": float(np.max(gates)),
    }


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_summary(per_seed_rows: list[dict], condition: str) -> dict:
    searched = np.asarray(
        [r["conditions"]["searched_expression"]["readout_accuracy"] for r in per_seed_rows],
        dtype=np.float64,
    )
    baseline = np.asarray(
        [r["conditions"][condition]["readout_accuracy"] for r in per_seed_rows],
        dtype=np.float64,
    )
    delta = baseline - searched
    std = float(np.std(delta, ddof=1)) if delta.size > 1 else 0.0
    se = std / math.sqrt(delta.size) if delta.size > 0 else float("nan")
    return {
        "baseline_minus_searched_mean": float(np.mean(delta)),
        "baseline_minus_searched_std": std,
        "baseline_minus_searched_t": float(np.mean(delta) / se) if se > 0 else 0.0,
        "baseline_wins": int(np.sum(delta > 0.0)),
        "searched_wins": int(np.sum(delta < 0.0)),
        "ties": int(np.sum(delta == 0.0)),
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_report(results: dict, path: Path) -> None:
    agg = results["validation_aggregate"]
    paired = results["paired_vs_searched"]
    best_family = max(
        [c for c in agg if c != "searched_expression"],
        key=lambda c: agg[c]["readout_accuracy"]["mean"],
    )
    searched_acc = agg["searched_expression"]["readout_accuracy"]["mean"]
    best_acc = agg[best_family]["readout_accuracy"]["mean"]
    best_delta = paired[best_family]["baseline_minus_searched_mean"]

    lines = [
        "# Phase 2 Adversarial Baselines",
        "",
        "This sweep stress-tests the searched expression-derived plasticity gate against best-of-K structural baselines on the same delayed-memory reservoir task.",
        "",
        "## Setup",
        "",
        f"- Candidate families: {', '.join(FAMILIES)}.",
        f"- Best-of-K candidates per family: {results['config']['k_per_family']}.",
        f"- Selection seeds/trials: {results['config']['selection_seeds']} seeds x {results['config']['selection_test_trials']} trials.",
        f"- Held-out validation seeds/trials: {results['config']['validation_seeds']} seeds x {results['config']['validation_test_trials']} trials.",
        f"- Searched expression weights: `{[round(v, 4) for v in results['lead_weights']]}`.",
        "",
        "## Held-Out Validation",
        "",
        "| Condition | Accuracy mean | Accuracy std | Delta vs searched | Paired t | Wins vs searched | Gate mean | Gate std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, metrics in sorted(
        agg.items(),
        key=lambda item: item[1]["readout_accuracy"]["mean"],
        reverse=True,
    ):
        p = paired.get(condition, {})
        wins = "-" if condition == "searched_expression" else f"{p['baseline_wins']}/{results['config']['validation_seeds']}"
        delta = 0.0 if condition == "searched_expression" else p["baseline_minus_searched_mean"]
        t_stat = 0.0 if condition == "searched_expression" else p["baseline_minus_searched_t"]
        lines.append(
            f"| `{condition}` | {metrics['readout_accuracy']['mean']:.4f} | "
            f"{metrics['readout_accuracy']['std']:.4f} | {delta:+.4f} | {t_stat:+.2f} | {wins} | "
            f"{metrics['gate_mean']['mean']:.3f} | {metrics['gate_std']['mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Best Candidate Selected Per Family",
            "",
            "| Family | Candidate | Selection accuracy | Held-out accuracy | Held-out delta |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for family, info in results["selected_candidates"].items():
        condition = f"{family}_best_of_k"
        lines.append(
            f"| `{family}` | {info['candidate_index']} | {info['selection_accuracy_mean']:.4f} | "
            f"{agg[condition]['readout_accuracy']['mean']:.4f} | "
            f"{paired[condition]['baseline_minus_searched_mean']:+.4f} |"
        )

    lines.extend(["", "## Bottom Line", ""])
    if best_delta > 0:
        lines.append(
            f"A baseline wins: `{best_family}` beats the searched expression gate by {best_delta:+.4f} mean paired accuracy "
            f"({best_acc:.4f} vs {searched_acc:.4f}). This is a small but real held-out reversal in this run."
        )
    else:
        lines.append(
            f"No adversarial baseline beat the searched expression gate on held-out paired validation. "
            f"The strongest baseline was `{best_family}` at {best_acc:.4f}, {best_delta:+.4f} below searched."
        )
    lines.append("")
    lines.append(f"Runtime: {results['runtime_seconds']:.2f} seconds.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-per-family", type=int, default=64)
    parser.add_argument("--selection-seeds", type=int, default=6)
    parser.add_argument("--selection-test-trials", type=int, default=192)
    parser.add_argument("--validation-seeds", type=int, default=32)
    parser.add_argument("--validation-test-trials", type=int, default=768)
    parser.add_argument("--candidate-seed", type=int, default=20260524)
    parser.add_argument("--workers", type=int, default=min(12, cpu_count()))
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    weights = load_lead_weights()
    dev = pg.make_development(pg.Config().n_neurons)
    searched_gate = pg.gates_from_weights(dev["features"], weights)

    selection_seeds = tuple(range(args.selection_seeds))
    selection_tasks = [
        (family, idx, searched_gate.tolist(), args.candidate_seed, selection_seeds, args.selection_test_trials)
        for family in FAMILIES
        for idx in range(args.k_per_family)
    ]
    print(f"Selection: {len(selection_tasks)} candidates over {len(selection_seeds)} paired seeds", flush=True)
    with Pool(processes=max(1, args.workers)) as pool:
        candidate_scores = pool.map(selection_worker, selection_tasks)

    selected = {}
    for family in FAMILIES:
        fam_rows = [r for r in candidate_scores if r["family"] == family]
        selected[family] = max(fam_rows, key=lambda r: r["selection_accuracy_mean"])

    validation_seeds = tuple(range(args.validation_seeds))
    validation_cfg = base_config(args.validation_test_trials, validation_seeds)
    validation_dev = pg.make_development(validation_cfg.n_neurons)
    validation_searched_gate = pg.gates_from_weights(validation_dev["features"], weights)
    gates_by_condition = {"searched_expression": validation_searched_gate}
    for family, info in selected.items():
        candidate = make_candidate(
            family,
            int(info["candidate_index"]),
            validation_dev,
            validation_searched_gate,
            args.candidate_seed,
        )
        gates_by_condition[candidate["condition"]] = candidate["gate"]

    print(f"Validation: {len(gates_by_condition)} conditions over {len(validation_seeds)} paired seeds", flush=True)
    bundles = pg.make_bundles(validation_seeds, validation_cfg, validation_dev, args.validation_test_trials)
    per_seed = []
    for bundle in bundles:
        seed_result = {"seed": bundle.seed, "conditions": {}}
        for condition, gates in gates_by_condition.items():
            train = pg.simulate(bundle.train_inputs, bundle.reservoir, gates, validation_cfg)
            test = pg.simulate(bundle.test_inputs, bundle.reservoir, gates, validation_cfg)
            seed_result["conditions"][condition] = {
                "readout_accuracy": pg.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, validation_cfg),
                "prequery_class_separation": pg.class_separation(test["prequery_state"], bundle.test_labels, validation_cfg.n_classes),
                "cue_to_prequery_cosine_retention": pg.cosine_retention(test["early_state"], test["prequery_state"]),
                "final_fast_weight_energy": float(test["fast_energy"][-1]),
                "gate_mean": float(np.mean(gates)),
                "gate_std": float(np.std(gates)),
                "gate_min": float(np.min(gates)),
                "gate_max": float(np.max(gates)),
            }
        per_seed.append(seed_result)

    aggregate = {}
    for condition in gates_by_condition:
        aggregate[condition] = {}
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
            "gate_mean",
            "gate_std",
            "gate_min",
            "gate_max",
        ):
            aggregate[condition][metric] = summarize(
                [r["conditions"][condition][metric] for r in per_seed]
            )

    paired = {
        condition: paired_summary(per_seed, condition)
        for condition in gates_by_condition
        if condition != "searched_expression"
    }

    flat_validation = []
    for seed_row in per_seed:
        for condition, metrics in seed_row["conditions"].items():
            flat_validation.append({"seed": seed_row["seed"], "condition": condition, **metrics})

    summary_rows = []
    for condition, metrics in aggregate.items():
        row = {
            "condition": condition,
            "accuracy_mean": metrics["readout_accuracy"]["mean"],
            "accuracy_std": metrics["readout_accuracy"]["std"],
            "separation_mean": metrics["prequery_class_separation"]["mean"],
            "retention_mean": metrics["cue_to_prequery_cosine_retention"]["mean"],
            "fast_energy_mean": metrics["final_fast_weight_energy"]["mean"],
            "gate_mean": metrics["gate_mean"]["mean"],
            "gate_std": metrics["gate_std"]["mean"],
            "delta_vs_searched": 0.0 if condition == "searched_expression" else paired[condition]["baseline_minus_searched_mean"],
            "wins_vs_searched": "" if condition == "searched_expression" else paired[condition]["baseline_wins"],
        }
        summary_rows.append(row)

    results = {
        "config": {
            "k_per_family": args.k_per_family,
            "selection_seeds": args.selection_seeds,
            "selection_test_trials": args.selection_test_trials,
            "validation_seeds": args.validation_seeds,
            "validation_test_trials": args.validation_test_trials,
            "candidate_seed": args.candidate_seed,
            "workers": args.workers,
            "task_config": asdict(validation_cfg),
        },
        "families": list(FAMILIES),
        "lead_weights": weights.tolist(),
        "searched_gate_summary": pg.gate_summary(validation_searched_gate, validation_dev),
        "selected_candidates": selected,
        "validation_aggregate": aggregate,
        "paired_vs_searched": paired,
        "per_seed": per_seed,
        "runtime_seconds": time.time() - t0,
    }

    (RESULTS_DIR / "adversarial_baselines_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_csv(
        RESULTS_DIR / "candidate_selection_scores.csv",
        candidate_scores,
        [
            "family",
            "candidate_index",
            "selection_accuracy_mean",
            "selection_accuracy_std",
            "gate_mean",
            "gate_std",
            "gate_min",
            "gate_max",
        ],
    )
    write_csv(
        RESULTS_DIR / "validation_per_seed.csv",
        flat_validation,
        [
            "seed",
            "condition",
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
            "gate_mean",
            "gate_std",
            "gate_min",
            "gate_max",
        ],
    )
    write_csv(
        RESULTS_DIR / "validation_summary.csv",
        summary_rows,
        [
            "condition",
            "accuracy_mean",
            "accuracy_std",
            "separation_mean",
            "retention_mean",
            "fast_energy_mean",
            "gate_mean",
            "gate_std",
            "delta_vs_searched",
            "wins_vs_searched",
        ],
    )
    write_report(results, OUT_DIR / "RESULTS.md")
    print(f"Done in {results['runtime_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
