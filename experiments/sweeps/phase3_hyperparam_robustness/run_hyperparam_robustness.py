#!/usr/bin/env python3
"""Phase-3 model-dynamics robustness sweep for expression plasticity gates."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "experiments" / "prototypes"
SEARCH_RESULTS = SRC / "results" / "plasticity_gate_search_results.json"
OUT = ROOT / "results" / "sweeps" / "phase3_hyperparam_robustness"
RESULTS = OUT / "results"

sys.path.insert(0, str(SRC))
import run_plasticity_gate_search as base  # noqa: E402


STRESS = {
    "delay_steps": 32,
    "train_trials": 32,
    "distractor_prob": 0.85,
    "distractor_scale": 1.80,
    "query_scale": 0.15,
    "input_noise": 0.06,
    "ridge_l2": 0.20,
}

SWEEPS = {
    "leak": [0.22, 0.34, 0.48],
    "recurrent_radius": [0.42, 0.58, 0.74],
    "trace_gain": [0.55, 0.95, 1.35],
    "fast_lr": [0.45, 0.90, 1.35],
    "fast_decay": [0.930, 0.965, 0.985],
    "ridge_l2": [0.05, 0.20, 0.80],
    "input_scale": [0.90, 1.35, 1.80],
    "distractor_scale": [1.20, 1.80, 2.40],
}

CONDITIONS = (
    "searched_expression",
    "sample_only",
    "homogeneous_mean",
    "matched_random_gate",
    "best_smooth_positional",
    "no_plasticity",
)


def load_lead_weights() -> np.ndarray:
    if SEARCH_RESULTS.exists():
        data = json.loads(SEARCH_RESULTS.read_text(encoding="utf-8"))
        return np.asarray(data["search"]["best_weights"], dtype=np.float64)
    return base.HAND_SET_WEIGHTS.copy()


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def bootstrap_ci(deltas: np.ndarray, seed: int = 13, n_boot: int = 4000) -> tuple[float, float]:
    if deltas.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, deltas.size, size=(n_boot, deltas.size))
    means = deltas[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def paired_delta(per_seed: list[dict], condition: str) -> dict[str, float]:
    expr = np.asarray(
        [r["conditions"]["searched_expression"]["readout_accuracy"] for r in per_seed],
        dtype=np.float64,
    )
    other = np.asarray(
        [r["conditions"][condition]["readout_accuracy"] for r in per_seed],
        dtype=np.float64,
    )
    delta = expr - other
    lo, hi = bootstrap_ci(delta)
    return {
        "expression_minus_condition_mean": float(np.mean(delta)),
        "ci95_low": lo,
        "ci95_high": hi,
        "expression_wins": int(np.sum(delta > 0.0)),
        "condition_wins": int(np.sum(delta < 0.0)),
        "ties": int(np.sum(delta == 0.0)),
    }


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def gate_summary(gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "gate_mean": float(np.mean(gates)),
        "gate_std": float(np.std(gates)),
        "gate_min": float(np.min(gates)),
        "gate_max": float(np.max(gates)),
        "corr_sample": safe_corr(gates, dev["sample_morphogen"]),
        "corr_distractor": safe_corr(gates, dev["distractor_morphogen"]),
        "corr_position": safe_corr(gates, dev["position"]),
    }


def cfg_from_args(args: argparse.Namespace, seeds: tuple[int, ...]) -> base.Config:
    return replace(
        base.Config(),
        **STRESS,
        test_trials=args.test_trials,
        search_test_trials=args.selection_test_trials,
        validation_seeds=seeds,
        search_seeds=tuple(range(args.selection_seeds)),
    )


def regime_rows() -> list[dict]:
    rows = [{"regime": "stress_baseline", "axis": "baseline", "value": "baseline", **STRESS}]
    seen = {tuple(sorted(STRESS.items()))}
    for axis, values in SWEEPS.items():
        for value in values:
            params = dict(STRESS)
            params[axis] = value
            key = tuple(sorted(params.items()))
            if key in seen:
                continue
            seen.add(key)
            rows.append({"regime": f"{axis}_{value:g}", "axis": axis, "value": value, **params})
    return rows


def cfg_for_regime(base_cfg: base.Config, row: dict) -> base.Config:
    return replace(
        base_cfg,
        delay_steps=int(row["delay_steps"]),
        train_trials=int(row["train_trials"]),
        distractor_prob=float(row["distractor_prob"]),
        distractor_scale=float(row["distractor_scale"]),
        query_scale=float(row["query_scale"]),
        input_noise=float(row["input_noise"]),
        ridge_l2=float(row["ridge_l2"]),
        leak=float(row.get("leak", base_cfg.leak)),
        recurrent_radius=float(row.get("recurrent_radius", base_cfg.recurrent_radius)),
        trace_gain=float(row.get("trace_gain", base_cfg.trace_gain)),
        fast_lr=float(row.get("fast_lr", base_cfg.fast_lr)),
        fast_decay=float(row.get("fast_decay", base_cfg.fast_decay)),
        input_scale=float(row.get("input_scale", base_cfg.input_scale)),
    )


def matched_random_gate(reference: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = rng.normal(0.0, 1.0, size=reference.shape[0])
    kernel_x = np.linspace(-2.5, 2.5, 17)
    kernel = np.exp(-(kernel_x**2))
    kernel /= np.sum(kernel)
    smooth = np.convolve(field, kernel, mode="same")
    order = np.argsort(smooth)
    out = np.empty_like(reference)
    out[order] = np.sort(reference)
    return out


def positional_candidate(dev: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    x = dev["position"]
    kind = rng.choice(["poly", "fourier", "rbf"])
    if kind == "poly":
        basis = np.column_stack(
            [
                np.ones_like(x),
                x,
                0.5 * (3.0 * x**2 - 1.0),
                0.5 * (5.0 * x**3 - 3.0 * x),
                (35.0 * x**4 - 30.0 * x**2 + 3.0) / 8.0,
            ]
        )
        w = rng.normal(0.0, rng.choice([0.8, 1.5, 2.4]), size=basis.shape[1])
        signal = basis @ w
    elif kind == "fourier":
        signal = rng.normal(0.0, 0.8)
        for h in range(1, int(rng.integers(2, 6)) + 1):
            signal += rng.normal(0.0, 1.3 / math.sqrt(h)) * np.sin(h * math.pi * (x + 1.0) + rng.uniform(0.0, 2.0 * math.pi))
            signal += rng.normal(0.0, 1.3 / math.sqrt(h)) * np.cos(h * math.pi * (x + 1.0) + rng.uniform(0.0, 2.0 * math.pi))
    else:
        centers = rng.uniform(-1.0, 1.0, size=4)
        widths = rng.uniform(0.18, 0.70, size=4)
        amps = rng.normal(0.0, 2.0, size=4)
        signal = sum(a * np.exp(-((x - c) / w) ** 2) for a, c, w in zip(amps, centers, widths, strict=True))
        signal += rng.normal(0.0, 0.8)
    return base.sigmoid(signal)


def select_best_positional(
    dev: dict[str, np.ndarray],
    cfg: base.Config,
    expression_gates: np.ndarray,
    args: argparse.Namespace,
) -> dict:
    seeds = tuple(range(args.selection_seeds))
    bundles = base.make_bundles(seeds, cfg, dev, args.selection_test_trials)
    rng = np.random.default_rng(args.seed + 911)
    best = {
        "index": -1,
        "selection_accuracy_mean": -1.0,
        "selection_accuracy_std": 0.0,
        "gate": np.full(cfg.n_neurons, float(np.mean(expression_gates))),
    }
    for i in range(args.positional_candidates):
        gates = positional_candidate(dev, rng)
        if float(np.std(gates)) < 0.04:
            continue
        m = base.evaluate_gate_on_bundles(gates, bundles, cfg, include_dynamics=True)
        score = m["accuracy_mean"] + 0.015 * math.tanh(m["separation_mean"])
        if score > best["selection_accuracy_mean"]:
            best = {
                "index": i,
                "selection_score": float(score),
                "selection_accuracy_mean": m["accuracy_mean"],
                "selection_accuracy_std": m["accuracy_std"],
                "selection_separation_mean": m["separation_mean"],
                "gate": gates,
            }
    return best


def gates_by_condition(
    dev: dict[str, np.ndarray],
    weights: np.ndarray,
    best_positional_gate: np.ndarray,
    random_seed: int,
) -> dict[str, np.ndarray]:
    expression = base.gates_from_weights(dev["features"], weights)
    sample_weights = np.asarray([weights[0], weights[1]], dtype=np.float64)
    sample_features = np.column_stack([np.ones(expression.shape[0]), dev["sample_morphogen"]])
    sample_only = base.sigmoid(sample_features @ sample_weights)
    return {
        "searched_expression": expression,
        "sample_only": sample_only,
        "homogeneous_mean": np.full_like(expression, float(np.mean(expression))),
        "matched_random_gate": matched_random_gate(expression, random_seed),
        "best_smooth_positional": best_positional_gate,
        "no_plasticity": np.zeros_like(expression),
    }


def evaluate_regime(row: dict, cfg: base.Config, dev: dict[str, np.ndarray], gates: dict[str, np.ndarray]) -> dict:
    bundles = base.make_bundles(tuple(cfg.validation_seeds), cfg, dev, cfg.test_trials)
    per_seed = []
    for bundle in bundles:
        seed_row = {"seed": bundle.seed, "conditions": {}}
        for condition, gate in gates.items():
            train = base.simulate(bundle.train_inputs, bundle.reservoir, gate, cfg)
            test = base.simulate(bundle.test_inputs, bundle.reservoir, gate, cfg)
            seed_row["conditions"][condition] = {
                "readout_accuracy": base.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg),
                "prequery_class_separation": base.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes),
                "cue_to_prequery_cosine_retention": base.cosine_retention(test["early_state"], test["prequery_state"]),
                "final_fast_weight_energy": float(test["fast_energy"][-1]),
            }
        per_seed.append(seed_row)

    aggregate = {}
    for condition in CONDITIONS:
        aggregate[condition] = {}
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
        ):
            aggregate[condition][metric] = summarize([r["conditions"][condition][metric] for r in per_seed])

    paired = {condition: paired_delta(per_seed, condition) for condition in CONDITIONS if condition != "searched_expression"}
    acc = {condition: aggregate[condition]["readout_accuracy"]["mean"] for condition in CONDITIONS}
    best_control = max((c for c in CONDITIONS if c != "searched_expression"), key=lambda c: acc[c])
    return {
        "regime": row["regime"],
        "axis": row["axis"],
        "value": row["value"],
        "parameters": {k: row[k] for k in STRESS},
        "model_parameters": {
            "leak": cfg.leak,
            "recurrent_radius": cfg.recurrent_radius,
            "trace_gain": cfg.trace_gain,
            "fast_lr": cfg.fast_lr,
            "fast_decay": cfg.fast_decay,
            "ridge_l2": cfg.ridge_l2,
            "input_scale": cfg.input_scale,
            "distractor_scale": cfg.distractor_scale,
        },
        "aggregate": aggregate,
        "paired_vs_expression": paired,
        "best_control": best_control,
        "expression_minus_best_control": float(acc["searched_expression"] - acc[best_control]),
        "per_seed": per_seed,
    }


def flat_rows(results: dict) -> tuple[list[dict], list[dict]]:
    summary_rows = []
    per_seed_rows = []
    for regime in results["regimes"]:
        for condition, metrics in regime["aggregate"].items():
            paired = regime["paired_vs_expression"].get(condition, {})
            summary_rows.append(
                {
                    "regime": regime["regime"],
                    "axis": regime["axis"],
                    "value": regime["value"],
                    "condition": condition,
                    "accuracy_mean": metrics["readout_accuracy"]["mean"],
                    "accuracy_std": metrics["readout_accuracy"]["std"],
                    "separation_mean": metrics["prequery_class_separation"]["mean"],
                    "retention_mean": metrics["cue_to_prequery_cosine_retention"]["mean"],
                    "fast_energy_mean": metrics["final_fast_weight_energy"]["mean"],
                    "delta_expression_minus_condition": 0.0 if condition == "searched_expression" else paired["expression_minus_condition_mean"],
                    "delta_ci95_low": "" if condition == "searched_expression" else paired["ci95_low"],
                    "delta_ci95_high": "" if condition == "searched_expression" else paired["ci95_high"],
                    "expression_wins": "" if condition == "searched_expression" else paired["expression_wins"],
                    "condition_wins": "" if condition == "searched_expression" else paired["condition_wins"],
                    "best_control": regime["best_control"],
                    "expression_minus_best_control": regime["expression_minus_best_control"],
                }
            )
        for seed_row in regime["per_seed"]:
            for condition, metrics in seed_row["conditions"].items():
                per_seed_rows.append(
                    {
                        "regime": regime["regime"],
                        "axis": regime["axis"],
                        "value": regime["value"],
                        "seed": seed_row["seed"],
                        "condition": condition,
                        **metrics,
                    }
                )
    return summary_rows, per_seed_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_claim_recommendation(results: dict) -> str:
    deltas = np.asarray([r["expression_minus_best_control"] for r in results["regimes"]], dtype=np.float64)
    win_rate = float(np.mean(deltas > 0.0))
    if win_rate >= 0.75 and float(np.min(deltas)) > -0.015:
        return (
            "Claim expression gates are broadly robust across modest reservoir/plasticity hyperparameter perturbations, "
            "but report the small failure cases rather than implying universal dominance."
        )
    if win_rate >= 0.50:
        return (
            "Claim conditional robustness: expression gates usually survive dynamics perturbations, but the paper should state "
            "that matched structural controls can catch or beat them in specific dynamical regimes."
        )
    return (
        "Do not claim robust expression-gate superiority from this sweep. Frame the result as regime-dependent and use the "
        "failure regions to motivate either stronger searches or narrower claims."
    )


def write_report(results: dict) -> None:
    regimes = results["regimes"]
    deltas = np.asarray([r["expression_minus_best_control"] for r in regimes], dtype=np.float64)
    winners = sum(1 for d in deltas if d > 0.0)
    failures = sorted(regimes, key=lambda r: r["expression_minus_best_control"])[:6]
    robust = sorted(regimes, key=lambda r: r["expression_minus_best_control"], reverse=True)[:6]
    baseline = next(r for r in regimes if r["regime"] == "stress_baseline")

    lines = [
        "# Phase 3 Hyperparameter Robustness",
        "",
        "Goal: test model-dynamics robustness around the stress setup, not just task difficulty.",
        "",
        "## Setup",
        "",
        f"- Validation: {results['config']['validation_seeds']} seeds x {results['config']['test_trials']} trials.",
        f"- Smooth positional control selection: {results['config']['selection_seeds']} seeds x {results['config']['selection_test_trials']} trials, {results['config']['positional_candidates']} candidates.",
        f"- Searched expression weights: `{[round(v, 4) for v in results['lead_weights']]}`.",
        f"- Best smooth positional candidate: index {results['best_smooth_positional']['index']}, selection accuracy {results['best_smooth_positional']['selection_accuracy_mean']:.4f}.",
        "",
        "## Overall Result",
        "",
        f"- Expression beats the strongest non-expression control in {winners}/{len(regimes)} regimes.",
        f"- Mean expression-minus-best-control delta: {float(np.mean(deltas)):+.4f}; worst {float(np.min(deltas)):+.4f}; best {float(np.max(deltas)):+.4f}.",
        f"- Recommendation: {results['recommendation']}",
        "",
        "## Stress Baseline",
        "",
        "| Condition | Accuracy | Separation | Retention |",
        "|---|---:|---:|---:|",
    ]
    for condition, metrics in sorted(
        baseline["aggregate"].items(),
        key=lambda item: item[1]["readout_accuracy"]["mean"],
        reverse=True,
    ):
        lines.append(
            f"| `{condition}` | {metrics['readout_accuracy']['mean']:.4f} +/- {metrics['readout_accuracy']['std']:.4f} | "
            f"{metrics['prequery_class_separation']['mean']:.3f} | {metrics['cue_to_prequery_cosine_retention']['mean']:.3f} |"
        )

    lines.extend(["", "## Robust Regions", ""])
    for row in robust:
        expr = row["aggregate"]["searched_expression"]["readout_accuracy"]["mean"]
        ctrl = row["aggregate"][row["best_control"]]["readout_accuracy"]["mean"]
        lines.append(
            f"- `{row['regime']}`: expression {expr:.4f} vs `{row['best_control']}` {ctrl:.4f}; delta {row['expression_minus_best_control']:+.4f}."
        )

    lines.extend(["", "## Failure / Fragile Regions", ""])
    for row in failures:
        expr = row["aggregate"]["searched_expression"]["readout_accuracy"]["mean"]
        ctrl = row["aggregate"][row["best_control"]]["readout_accuracy"]["mean"]
        lines.append(
            f"- `{row['regime']}`: expression {expr:.4f} vs `{row['best_control']}` {ctrl:.4f}; delta {row['expression_minus_best_control']:+.4f}."
        )

    lines.extend(["", "## Gate Summaries", ""])
    for condition, summary in results["gate_summaries"].items():
        lines.append(
            f"- `{condition}`: mean {summary['gate_mean']:.3f}, std {summary['gate_std']:.3f}, "
            f"corr sample {summary['corr_sample']:+.3f}, corr distractor {summary['corr_distractor']:+.3f}, corr position {summary['corr_position']:+.3f}."
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `results/hyperparam_robustness_results.json`: full nested results.",
            "- `results/regime_condition_summary.csv`: aggregate condition metrics and paired deltas.",
            "- `results/per_seed_metrics.csv`: per-seed condition metrics.",
            f"- Runtime: {results['runtime_seconds']:.1f} seconds.",
        ]
    )
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict:
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    validation_seeds = tuple(range(args.validation_seeds))
    base_cfg = cfg_from_args(args, validation_seeds)
    dev = base.make_development(base_cfg.n_neurons)
    weights = load_lead_weights()
    expression_gates = base.gates_from_weights(dev["features"], weights)
    positional = select_best_positional(dev, base_cfg, expression_gates, args)
    gates = gates_by_condition(dev, weights, positional["gate"], args.seed + 12345)
    gate_summaries = {condition: gate_summary(gate, dev) for condition, gate in gates.items()}

    regime_results = []
    for i, row in enumerate(regime_rows(), start=1):
        cfg = cfg_for_regime(base_cfg, row)
        print(f"[{i:02d}/{len(regime_rows())}] evaluating {row['regime']}", flush=True)
        regime_results.append(evaluate_regime(row, cfg, dev, gates))

    results = {
        "config": {
            "validation_seeds": args.validation_seeds,
            "test_trials": args.test_trials,
            "selection_seeds": args.selection_seeds,
            "selection_test_trials": args.selection_test_trials,
            "positional_candidates": args.positional_candidates,
            "seed": args.seed,
            "base_task_config": asdict(base_cfg),
            "stress_setup": STRESS,
            "sweeps": SWEEPS,
        },
        "lead_weights": weights.tolist(),
        "conditions": list(CONDITIONS),
        "best_smooth_positional": {
            k: v for k, v in positional.items() if k != "gate"
        }
        | {"gate_summary": gate_summary(positional["gate"], dev)},
        "gate_summaries": gate_summaries,
        "regimes": regime_results,
        "runtime_seconds": time.time() - t0,
    }
    results["recommendation"] = make_claim_recommendation(results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-seeds", type=int, default=6)
    parser.add_argument("--test-trials", type=int, default=160)
    parser.add_argument("--selection-seeds", type=int, default=4)
    parser.add_argument("--selection-test-trials", type=int, default=120)
    parser.add_argument("--positional-candidates", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260524)
    args = parser.parse_args()

    results = run(args)
    (RESULTS / "hyperparam_robustness_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary_rows, per_seed_rows = flat_rows(results)
    write_csv(RESULTS / "regime_condition_summary.csv", summary_rows)
    write_csv(RESULTS / "per_seed_metrics.csv", per_seed_rows)
    write_report(results)
    print(f"wrote {OUT / 'RESULTS.md'} and {RESULTS / 'hyperparam_robustness_results.json'}", flush=True)


if __name__ == "__main__":
    main()
