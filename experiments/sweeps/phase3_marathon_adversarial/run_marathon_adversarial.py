#!/usr/bin/env python3
"""Phase-3 adversarial baseline suite for expression-gated plasticity."""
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
OUT_DIR = ROOT / "results" / "sweeps" / "phase3_marathon_adversarial"
RESULTS_DIR = OUT_DIR / "results"

sys.path.insert(0, str(SEARCH_DIR))
import run_plasticity_gate_search as pg  # noqa: E402


FAMILIES = (
    "random_smooth",
    "matched_random_field",
    "positional_polynomial",
    "sinusoidal_only",
    "cppn_mlp",
    "direct_spline",
    "low_rank_feature",
)

REGIMES = [
    dict(
        name="baseline_stress",
        delay_steps=32,
        train_trials=32,
        distractor_prob=0.85,
        distractor_scale=1.80,
        query_scale=0.15,
        input_noise=0.06,
        ridge_l2=0.20,
    ),
    dict(
        name="compound_hard",
        delay_steps=48,
        train_trials=16,
        distractor_prob=0.95,
        distractor_scale=2.40,
        query_scale=0.08,
        input_noise=0.07,
        ridge_l2=0.25,
    ),
    dict(
        name="tiny_train",
        delay_steps=32,
        train_trials=12,
        distractor_prob=0.85,
        distractor_scale=1.80,
        query_scale=0.15,
        input_noise=0.06,
        ridge_l2=0.30,
    ),
    dict(
        name="noise_robust",
        delay_steps=32,
        train_trials=32,
        distractor_prob=0.90,
        distractor_scale=2.10,
        query_scale=0.10,
        input_noise=0.10,
        ridge_l2=0.25,
    ),
    dict(
        name="easy_saturated",
        delay_steps=16,
        train_trials=64,
        distractor_prob=0.45,
        distractor_scale=1.20,
        query_scale=0.35,
        input_noise=0.04,
        ridge_l2=0.15,
    ),
]


def load_lead_weights() -> np.ndarray:
    if SEARCH_RESULTS.exists():
        data = json.loads(SEARCH_RESULTS.read_text(encoding="utf-8"))
        return np.asarray(data["search"]["best_weights"], dtype=np.float64)
    return pg.HAND_SET_WEIGHTS.copy()


def regime_config(row: dict, seeds: tuple[int, ...], test_trials: int) -> pg.Config:
    return replace(
        pg.Config(),
        validation_seeds=seeds,
        search_seeds=tuple(range(min(4, len(seeds)))),
        test_trials=test_trials,
        search_test_trials=min(192, test_trials),
        **{k: row[k] for k in row if k != "name"},
    )


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return (values - np.mean(values)) / (np.std(values) + 1e-9)


def rescale_to_reference(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    out = np.mean(reference) + np.std(reference) * zscore(values)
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
    return zscore(smoothed)


def matched_values_by_order(order_signal: np.ndarray, reference: np.ndarray) -> np.ndarray:
    order = np.argsort(order_signal)
    values = np.sort(reference)
    out = np.empty_like(reference)
    out[order] = values
    return out


def random_smooth_gate(_dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    field = smooth_noise(rng, reference.shape[0], float(rng.uniform(1.5, 24.0)))
    if rng.random() < 0.55:
        return matched_values_by_order(field, reference)
    return np.clip(pg.sigmoid(float(rng.uniform(-1.6, 1.6)) + float(rng.uniform(0.8, 8.0)) * field), 0.0, 1.0)


def matched_random_field_gate(_dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return matched_values_by_order(smooth_noise(rng, reference.shape[0], float(rng.uniform(1.0, 28.0))), reference)


def positional_polynomial_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = dev["position"]
    basis = [np.ones_like(x)]
    basis.extend([x**d for d in range(1, int(rng.integers(3, 9)))])
    signal = np.column_stack(basis) @ rng.normal(0.0, 1.0, size=len(basis))
    if rng.random() < 0.50:
        return matched_values_by_order(signal, reference)
    return rescale_to_reference(signal, reference)


def sinusoidal_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = dev["position"]
    signal = np.zeros_like(x)
    phase_x = math.pi * (x + 1.0)
    for h in range(1, int(rng.integers(2, 10))):
        signal += rng.normal(0.0, 1.0 / math.sqrt(h)) * np.sin(h * phase_x + rng.uniform(0.0, 2.0 * math.pi))
        if rng.random() < 0.4:
            signal += rng.normal(0.0, 0.7 / math.sqrt(h)) * np.cos(h * phase_x + rng.uniform(0.0, 2.0 * math.pi))
    if rng.random() < 0.45:
        return matched_values_by_order(signal, reference)
    return rescale_to_reference(signal, reference)


def cppn_mlp_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = dev["position"]
    inputs = np.column_stack([x, np.abs(x), x * x, dev["sample_morphogen"], dev["distractor_morphogen"], dev["sinusoidal_expression"]])
    hidden = int(rng.integers(5, 18))
    z = inputs @ rng.normal(0.0, rng.uniform(0.6, 2.6), size=(inputs.shape[1], hidden)) + rng.normal(0.0, 1.0, size=hidden)
    act = rng.choice(["tanh", "sin", "gauss", "relu"])
    if act == "sin":
        h = np.sin(z)
    elif act == "gauss":
        h = np.exp(-(z**2))
    elif act == "relu":
        h = np.maximum(z, 0.0)
    else:
        h = np.tanh(z)
    signal = h @ rng.normal(0.0, rng.uniform(0.4, 2.0), size=h.shape[1]) + rng.normal(0.0, 0.8)
    if rng.random() < 0.45:
        return matched_values_by_order(signal, reference)
    return rescale_to_reference(signal, reference)


def direct_spline_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = dev["position"]
    knots = int(rng.integers(5, 13))
    knot_x = np.linspace(-1.0, 1.0, knots)
    knot_y = smooth_noise(rng, knots, float(rng.uniform(0.8, 2.5)))
    signal = np.interp(x, knot_x, knot_y)
    signal += rng.normal(0.0, rng.uniform(0.0, 0.20), size=x.shape[0])
    if rng.random() < 0.60:
        return matched_values_by_order(signal, reference)
    return rescale_to_reference(signal, reference)


def low_rank_feature_gate(dev: dict[str, np.ndarray], reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = dev["position"]
    base = np.column_stack(
        [
            np.ones_like(x),
            x,
            x * x,
            dev["sample_morphogen"],
            dev["distractor_morphogen"],
            dev["sinusoidal_expression"],
            dev["sample_morphogen"] * dev["distractor_morphogen"],
            np.sin(2.0 * math.pi * x),
            np.cos(2.0 * math.pi * x),
        ]
    )
    rank = int(rng.integers(1, 4))
    u = base @ rng.normal(0.0, 1.0, size=(base.shape[1], rank))
    v = rng.normal(0.0, 1.0, size=(rank,))
    signal = np.tanh(u) @ v
    if rng.random() < 0.40:
        signal += base @ rng.normal(0.0, 0.35, size=base.shape[1])
    if rng.random() < 0.55:
        return matched_values_by_order(signal, reference)
    return rescale_to_reference(signal, reference)


def make_candidate(family: str, index: int, dev: dict[str, np.ndarray], reference: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed + 100_000 * (FAMILIES.index(family) + 1) + index)
    makers = {
        "random_smooth": random_smooth_gate,
        "matched_random_field": matched_random_field_gate,
        "positional_polynomial": positional_polynomial_gate,
        "sinusoidal_only": sinusoidal_gate,
        "cppn_mlp": cppn_mlp_gate,
        "direct_spline": direct_spline_gate,
        "low_rank_feature": low_rank_feature_gate,
    }
    gates = makers[family](dev, reference, rng)
    return {"condition": f"{family}_best_of_k", "family": family, "candidate_index": index, "gate": gates}


def evaluate_gate_on_seeds(gates: np.ndarray, cfg: pg.Config, dev: dict[str, np.ndarray], seeds: tuple[int, ...], test_trials: int, include_dynamics: bool) -> list[dict]:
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


def selection_worker(args: tuple[str, int, list[float], int, tuple[int, ...], int, dict]) -> dict:
    family, index, reference_list, candidate_seed, seeds, test_trials, regime = args
    cfg = regime_config(regime, seeds, test_trials)
    dev = pg.make_development(cfg.n_neurons)
    reference = np.asarray(reference_list, dtype=np.float64)
    candidate = make_candidate(family, index, dev, reference, candidate_seed)
    rows = evaluate_gate_on_seeds(candidate["gate"], cfg, dev, seeds, test_trials, include_dynamics=True)
    accs = [r["readout_accuracy"] for r in rows]
    seps = [r["prequery_class_separation"] for r in rows]
    score = float(np.mean(accs) + 0.020 * math.tanh(float(np.mean(seps)) / 2.0))
    gates = candidate["gate"]
    return {
        "family": family,
        "candidate_index": index,
        "selection_score": score,
        "selection_accuracy_mean": float(np.mean(accs)),
        "selection_separation_mean": float(np.mean(seps)),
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


def paired_delta(per_seed: list[dict], condition: str, metric: str) -> dict:
    expr = np.asarray([r["conditions"]["searched_expression"][metric] for r in per_seed], dtype=np.float64)
    other = np.asarray([r["conditions"][condition][metric] for r in per_seed], dtype=np.float64)
    delta = other - expr
    sd = float(np.std(delta, ddof=1)) if delta.size > 1 else 0.0
    se = sd / math.sqrt(delta.size) if delta.size else float("nan")
    return {
        "baseline_minus_expression_mean": float(np.mean(delta)),
        "baseline_minus_expression_std": sd,
        "baseline_minus_expression_t": float(np.mean(delta) / se) if se > 0 else 0.0,
        "baseline_wins": int(np.sum(delta > 0.0)),
        "expression_wins": int(np.sum(delta < 0.0)),
        "ties": int(np.sum(delta == 0.0)),
        "n": int(delta.size),
    }


def evaluate_conditions(regime: dict, gates_by_condition: dict[str, np.ndarray], seeds: tuple[int, ...], test_trials: int) -> tuple[dict, list[dict]]:
    cfg = regime_config(regime, seeds, test_trials)
    dev = pg.make_development(cfg.n_neurons)
    bundles = pg.make_bundles(seeds, cfg, dev, test_trials)
    per_seed = []
    for bundle in bundles:
        seed_row = {"regime": regime["name"], "seed": bundle.seed, "conditions": {}}
        for condition, gates in gates_by_condition.items():
            train = pg.simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
            test = pg.simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
            seed_row["conditions"][condition] = {
                "readout_accuracy": pg.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg),
                "prequery_class_separation": pg.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes),
                "cue_to_prequery_cosine_retention": pg.cosine_retention(test["early_state"], test["prequery_state"]),
                "final_fast_weight_energy": float(test["fast_energy"][-1]),
                "gate_mean": float(np.mean(gates)),
                "gate_std": float(np.std(gates)),
            }
        per_seed.append(seed_row)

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
        ):
            aggregate[condition][metric] = summarize([r["conditions"][condition][metric] for r in per_seed])
    return aggregate, per_seed


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(results: dict) -> None:
    baseline = next(r for r in results["regime_evaluations"] if r["regime"] == "baseline_stress")
    agg = baseline["aggregate"]
    paired = baseline["paired_vs_expression"]
    conditions = [c for c in agg if c != "searched_expression"]
    best_acc = max(conditions, key=lambda c: agg[c]["readout_accuracy"]["mean"])
    best_sep = max(conditions + ["searched_expression"], key=lambda c: agg[c]["prequery_class_separation"]["mean"])
    transfer = results["transfer_summary"]
    expr_transfer = next(r for r in transfer if r["condition"] == "searched_expression")
    best_transfer = max([r for r in transfer if r["condition"] != "searched_expression"], key=lambda r: r["mean_accuracy_delta_vs_expression"])
    corrected = results["selection_bias_correction"]

    lines = [
        "# Phase 3 Adversarial Deep Baselines",
        "",
        "This suite expands phase2 with larger best-of-K structural baselines, direct spline and low-rank feature gates, multiple validation regimes, and a conservative winner's-curse correction for selected baselines.",
        "",
        "## Setup",
        "",
        f"- Candidate families: {', '.join(FAMILIES)}.",
        f"- Best-of-K candidates per family: {results['config']['k_per_family']}.",
        f"- Selection: {results['config']['selection_seeds']} seeds x {results['config']['selection_test_trials']} trials.",
        f"- Selection-bias audit: {results['config']['audit_seeds']} disjoint seeds x {results['config']['audit_test_trials']} trials.",
        f"- Validation regimes: {', '.join(r['name'] for r in REGIMES)}.",
        "",
        "## Baseline-Stress Held-Out Validation",
        "",
        "| Condition | Accuracy | Sep | Retention | Delta acc | Corrected delta | Wins | Gate mean/std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, metrics in sorted(agg.items(), key=lambda item: item[1]["readout_accuracy"]["mean"], reverse=True):
        if condition == "searched_expression":
            lines.append(
                f"| `{condition}` | {metrics['readout_accuracy']['mean']:.4f} | {metrics['prequery_class_separation']['mean']:.3f} | "
                f"{metrics['cue_to_prequery_cosine_retention']['mean']:.3f} | +0.0000 | +0.0000 | - | "
                f"{metrics['gate_mean']['mean']:.3f}/{metrics['gate_std']['mean']:.3f} |"
            )
            continue
        p = paired[condition]["readout_accuracy"]
        corr = corrected[condition]["optimism_adjusted_validation_delta"]
        lines.append(
            f"| `{condition}` | {metrics['readout_accuracy']['mean']:.4f} | {metrics['prequery_class_separation']['mean']:.3f} | "
            f"{metrics['cue_to_prequery_cosine_retention']['mean']:.3f} | {p['baseline_minus_expression_mean']:+.4f} | "
            f"{corr:+.4f} | {p['baseline_wins']}/{p['n']} | {metrics['gate_mean']['mean']:.3f}/{metrics['gate_std']['mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Selection-Bias Audit",
            "",
            "| Condition | Selection acc | Audit acc | Optimism | Raw validation delta | Corrected delta |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition, row in sorted(corrected.items(), key=lambda item: item[1]["optimism_adjusted_validation_delta"], reverse=True):
        lines.append(
            f"| `{condition}` | {row['selection_accuracy_mean']:.4f} | {row['audit_accuracy_mean']:.4f} | "
            f"{row['selection_optimism']:+.4f} | {row['raw_validation_delta']:+.4f} | {row['optimism_adjusted_validation_delta']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## Transfer and Robustness",
            "",
            "| Condition | Mean acc delta | Min acc delta | Mean sep delta | Positive regimes | Sep-positive regimes |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(transfer, key=lambda r: r["mean_accuracy_delta_vs_expression"], reverse=True):
        lines.append(
            f"| `{row['condition']}` | {row['mean_accuracy_delta_vs_expression']:+.4f} | "
            f"{row['min_accuracy_delta_vs_expression']:+.4f} | {row['mean_separation_delta_vs_expression']:+.3f} | "
            f"{row['positive_accuracy_regimes']}/{row['regimes']} | {row['positive_separation_regimes']}/{row['regimes']} |"
        )

    lines.extend(["", "## Interpretation", ""])
    raw_delta = paired[best_acc]["readout_accuracy"]["baseline_minus_expression_mean"]
    corrected_delta = corrected[best_acc]["optimism_adjusted_validation_delta"]
    if corrected_delta > 0.0:
        lines.append(
            f"- On raw accuracy, the strongest baseline is `{best_acc}` at {raw_delta:+.4f} paired delta, and it remains positive after the audit correction ({corrected_delta:+.4f})."
        )
    else:
        lines.append(
            f"- On raw accuracy, the strongest baseline is `{best_acc}` at {raw_delta:+.4f} paired delta, but the conservative audit correction brings it to {corrected_delta:+.4f}."
        )
    if best_sep == "searched_expression":
        lines.append("- On class separation, the expression gate is still the strongest baseline-stress condition.")
    else:
        sep_delta = paired[best_sep]["prequery_class_separation"]["baseline_minus_expression_mean"]
        lines.append(f"- On class separation, `{best_sep}` exceeds the expression gate on baseline stress by {sep_delta:+.3f}.")
    if best_transfer["mean_accuracy_delta_vs_expression"] > 0:
        lines.append(
            f"- Across validation regimes, `{best_transfer['condition']}` has the best mean accuracy transfer delta ({best_transfer['mean_accuracy_delta_vs_expression']:+.4f}); expression mean is {expr_transfer['mean_accuracy_delta_vs_expression']:+.4f} by definition."
        )
    else:
        lines.append("- Across validation regimes, no adversarial baseline has a positive mean accuracy delta against expression.")
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `results/phase3_adversarial_deep_results.json`: full configuration, selected candidates, per-seed metrics, aggregates, and correction data.",
            "- `results/candidate_selection_scores.csv`: all best-of-K selection scores.",
            "- `results/validation_summary.csv`: one row per regime and condition.",
            "- `results/validation_per_seed.csv`: per-seed validation rows.",
            "- `results/selection_bias_correction.csv`: disjoint audit correction table.",
            "",
            f"Runtime: {results['runtime_seconds']:.2f} seconds.",
        ]
    )
    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-per-family", type=int, default=96)
    parser.add_argument("--selection-seeds", type=int, default=8)
    parser.add_argument("--selection-test-trials", type=int, default=192)
    parser.add_argument("--audit-seeds", type=int, default=16)
    parser.add_argument("--audit-test-trials", type=int, default=384)
    parser.add_argument("--validation-seeds", type=int, default=32)
    parser.add_argument("--validation-test-trials", type=int, default=640)
    parser.add_argument("--candidate-seed", type=int, default=20260524)
    parser.add_argument("--workers", type=int, default=min(10, max(1, cpu_count() - 2)))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.k_per_family = 8
        args.selection_seeds = 2
        args.selection_test_trials = 64
        args.audit_seeds = 3
        args.audit_test_trials = 96
        args.validation_seeds = 3
        args.validation_test_trials = 128
        args.workers = min(4, max(1, cpu_count() - 2))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    weights = load_lead_weights()
    base_dev = pg.make_development(pg.Config().n_neurons)
    searched_gate = pg.gates_from_weights(base_dev["features"], weights)
    selection_regime = REGIMES[0]
    selection_seeds = tuple(range(args.selection_seeds))
    selection_tasks = [
        (family, idx, searched_gate.tolist(), args.candidate_seed, selection_seeds, args.selection_test_trials, selection_regime)
        for family in FAMILIES
        for idx in range(args.k_per_family)
    ]
    print(f"Selection: {len(selection_tasks)} candidates, {len(selection_seeds)} paired seeds, {args.workers} workers", flush=True)
    with Pool(processes=max(1, args.workers)) as pool:
        candidate_scores = pool.map(selection_worker, selection_tasks)

    selected = {}
    gates_by_condition = {"searched_expression": searched_gate}
    for family in FAMILIES:
        fam_rows = [r for r in candidate_scores if r["family"] == family]
        selected[family] = max(fam_rows, key=lambda r: r["selection_score"])
        candidate = make_candidate(family, int(selected[family]["candidate_index"]), base_dev, searched_gate, args.candidate_seed)
        gates_by_condition[candidate["condition"]] = candidate["gate"]

    print("Audit: evaluating selected baselines on disjoint seeds", flush=True)
    audit_seed_tuple = tuple(range(10_000, 10_000 + args.audit_seeds))
    audit_cfg = regime_config(selection_regime, audit_seed_tuple, args.audit_test_trials)
    correction = {}
    for family, info in selected.items():
        condition = f"{family}_best_of_k"
        rows = evaluate_gate_on_seeds(gates_by_condition[condition], audit_cfg, base_dev, audit_seed_tuple, args.audit_test_trials, include_dynamics=False)
        audit_acc = float(np.mean([r["readout_accuracy"] for r in rows]))
        correction[condition] = {
            "selection_accuracy_mean": info["selection_accuracy_mean"],
            "audit_accuracy_mean": audit_acc,
            "selection_optimism": max(0.0, float(info["selection_accuracy_mean"] - audit_acc)),
        }

    print(f"Validation: {len(gates_by_condition)} conditions x {len(REGIMES)} regimes", flush=True)
    regime_evaluations = []
    flat_summary = []
    flat_per_seed = []
    validation_seed_tuple = tuple(range(args.validation_seeds))
    for regime in REGIMES:
        print(f"  regime {regime['name']}", flush=True)
        aggregate, per_seed = evaluate_conditions(regime, gates_by_condition, validation_seed_tuple, args.validation_test_trials)
        paired = {
            condition: {
                metric: paired_delta(per_seed, condition, metric)
                for metric in ("readout_accuracy", "prequery_class_separation", "cue_to_prequery_cosine_retention")
            }
            for condition in gates_by_condition
            if condition != "searched_expression"
        }
        regime_evaluations.append({"regime": regime["name"], "aggregate": aggregate, "paired_vs_expression": paired, "per_seed": per_seed})
        for condition, metrics in aggregate.items():
            flat_summary.append(
                {
                    "regime": regime["name"],
                    "condition": condition,
                    "accuracy_mean": metrics["readout_accuracy"]["mean"],
                    "accuracy_std": metrics["readout_accuracy"]["std"],
                    "separation_mean": metrics["prequery_class_separation"]["mean"],
                    "retention_mean": metrics["cue_to_prequery_cosine_retention"]["mean"],
                    "fast_energy_mean": metrics["final_fast_weight_energy"]["mean"],
                    "gate_mean": metrics["gate_mean"]["mean"],
                    "gate_std": metrics["gate_std"]["mean"],
                    "accuracy_delta_vs_expression": 0.0 if condition == "searched_expression" else paired[condition]["readout_accuracy"]["baseline_minus_expression_mean"],
                    "separation_delta_vs_expression": 0.0 if condition == "searched_expression" else paired[condition]["prequery_class_separation"]["baseline_minus_expression_mean"],
                }
            )
        for seed_row in per_seed:
            for condition, metrics in seed_row["conditions"].items():
                flat_per_seed.append({"regime": regime["name"], "seed": seed_row["seed"], "condition": condition, **metrics})

    baseline_eval = next(r for r in regime_evaluations if r["regime"] == "baseline_stress")
    for condition in correction:
        raw = baseline_eval["paired_vs_expression"][condition]["readout_accuracy"]["baseline_minus_expression_mean"]
        correction[condition]["raw_validation_delta"] = raw
        correction[condition]["optimism_adjusted_validation_delta"] = raw - correction[condition]["selection_optimism"]

    transfer_summary = []
    for condition in gates_by_condition:
        rows = [r for r in flat_summary if r["condition"] == condition]
        acc_deltas = np.asarray([r["accuracy_delta_vs_expression"] for r in rows], dtype=np.float64)
        sep_deltas = np.asarray([r["separation_delta_vs_expression"] for r in rows], dtype=np.float64)
        transfer_summary.append(
            {
                "condition": condition,
                "mean_accuracy_delta_vs_expression": float(np.mean(acc_deltas)),
                "min_accuracy_delta_vs_expression": float(np.min(acc_deltas)),
                "mean_separation_delta_vs_expression": float(np.mean(sep_deltas)),
                "min_separation_delta_vs_expression": float(np.min(sep_deltas)),
                "positive_accuracy_regimes": int(np.sum(acc_deltas > 0.0)),
                "positive_separation_regimes": int(np.sum(sep_deltas > 0.0)),
                "regimes": len(rows),
            }
        )

    results = {
        "runtime_seconds": time.perf_counter() - start,
        "config": {
            "k_per_family": args.k_per_family,
            "selection_seeds": args.selection_seeds,
            "selection_test_trials": args.selection_test_trials,
            "audit_seeds": args.audit_seeds,
            "audit_test_trials": args.audit_test_trials,
            "validation_seeds": args.validation_seeds,
            "validation_test_trials": args.validation_test_trials,
            "candidate_seed": args.candidate_seed,
            "workers": args.workers,
            "quick": args.quick,
        },
        "families": list(FAMILIES),
        "regimes": REGIMES,
        "lead_weights": weights.tolist(),
        "searched_gate_summary": pg.gate_summary(searched_gate, base_dev),
        "selected_candidates": selected,
        "selection_bias_correction": correction,
        "transfer_summary": transfer_summary,
        "regime_evaluations": regime_evaluations,
    }

    (RESULTS_DIR / "phase3_adversarial_deep_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_csv(
        RESULTS_DIR / "candidate_selection_scores.csv",
        candidate_scores,
        ["family", "candidate_index", "selection_score", "selection_accuracy_mean", "selection_separation_mean", "selection_accuracy_std", "gate_mean", "gate_std", "gate_min", "gate_max"],
    )
    write_csv(
        RESULTS_DIR / "validation_summary.csv",
        flat_summary,
        ["regime", "condition", "accuracy_mean", "accuracy_std", "separation_mean", "retention_mean", "fast_energy_mean", "gate_mean", "gate_std", "accuracy_delta_vs_expression", "separation_delta_vs_expression"],
    )
    write_csv(
        RESULTS_DIR / "validation_per_seed.csv",
        flat_per_seed,
        ["regime", "seed", "condition", "readout_accuracy", "prequery_class_separation", "cue_to_prequery_cosine_retention", "final_fast_weight_energy", "gate_mean", "gate_std"],
    )
    correction_rows = [{"condition": k, **v} for k, v in correction.items()]
    write_csv(
        RESULTS_DIR / "selection_bias_correction.csv",
        correction_rows,
        ["condition", "selection_accuracy_mean", "audit_accuracy_mean", "selection_optimism", "raw_validation_delta", "optimism_adjusted_validation_delta"],
    )
    write_csv(
        RESULTS_DIR / "transfer_summary.csv",
        transfer_summary,
        ["condition", "mean_accuracy_delta_vs_expression", "min_accuracy_delta_vs_expression", "mean_separation_delta_vs_expression", "min_separation_delta_vs_expression", "positive_accuracy_regimes", "positive_separation_regimes", "regimes"],
    )
    write_report(results)
    print(f"Done in {results['runtime_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
