#!/usr/bin/env python3
"""Phase 3 layout meta-test for expression-aware plasticity gates.

The contrast is deliberately favorable to expression semantics: one compact
rule shares coefficients across layouts and task regimes, but it is allowed to
read the shifted sample/distractor morphogen fields. Positional controls are
also shared, but only see fixed anatomical coordinate features, sinusoids, or
smooth random fields.
"""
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
SEARCH_DIR = ROOT / "experiments" / "prototypes"
OUT = ROOT / "results" / "sweeps" / "phase3_layout_meta"
RESULTS = OUT / "results"

sys.path.insert(0, str(SEARCH_DIR))
import run_plasticity_gate_search as pg  # noqa: E402


LAYOUTS = (
    {"name": "canonical", "sample_center": -0.58, "distractor_center": 0.28, "sin_phase": 0.00},
    {"name": "sample_far_left", "sample_center": -0.78, "distractor_center": 0.08, "sin_phase": 0.25},
    {"name": "sample_midleft", "sample_center": -0.38, "distractor_center": 0.48, "sin_phase": -0.45},
    {"name": "crossed_near", "sample_center": -0.18, "distractor_center": -0.62, "sin_phase": 0.70},
    {"name": "right_sample", "sample_center": 0.18, "distractor_center": -0.28, "sin_phase": -0.85},
)

TASKS = (
    {
        "name": "baseline_stress",
        "delay_steps": 32,
        "train_trials": 32,
        "distractor_prob": 0.85,
        "distractor_scale": 1.80,
        "query_scale": 0.15,
    },
    {
        "name": "long_delay_sparse_train",
        "delay_steps": 48,
        "train_trials": 20,
        "distractor_prob": 0.90,
        "distractor_scale": 1.90,
        "query_scale": 0.12,
    },
    {
        "name": "heavy_distractor",
        "delay_steps": 36,
        "train_trials": 28,
        "distractor_prob": 0.96,
        "distractor_scale": 2.35,
        "query_scale": 0.10,
    },
)

EXPRESSION_FAMILIES = ("expr_signed_2", "expr_signed_3", "expr_signed_4")
FIXED_FAMILIES = ("fixed_coordinate", "fixed_sinusoidal", "fixed_random_smooth")


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def make_development(n: int, layout: dict) -> dict[str, np.ndarray]:
    x = np.linspace(-1.0, 1.0, n)
    sample = np.exp(-((x - layout["sample_center"]) / 0.34) ** 2)
    distractor = np.exp(-((x - layout["distractor_center"]) / 0.38) ** 2)
    sinusoidal = np.sin(2.5 * math.pi * (x + 1.0) + layout["sin_phase"])
    features = np.column_stack([np.ones(n), sample, distractor, sinusoidal])
    return {
        "position": x,
        "sample_morphogen": sample,
        "distractor_morphogen": distractor,
        "sinusoidal_expression": sinusoidal,
        "features": features,
    }


def task_config(task: dict, seeds: tuple[int, ...], trials: int, n_neurons: int) -> pg.Config:
    return replace(
        pg.Config(),
        n_neurons=n_neurons,
        delay_steps=task["delay_steps"],
        train_trials=task["train_trials"],
        test_trials=trials,
        validation_seeds=seeds,
        search_seeds=seeds,
        distractor_prob=task["distractor_prob"],
        distractor_scale=task["distractor_scale"],
        query_scale=task["query_scale"],
        input_noise=0.06,
        ridge_l2=0.20,
    )


def make_eval_grid(seeds: tuple[int, ...], trials: int, n_neurons: int) -> list[dict]:
    grid = []
    for task in TASKS:
        cfg = task_config(task, seeds, trials, n_neurons)
        for layout in LAYOUTS:
            dev = make_development(cfg.n_neurons, layout)
            bundles = pg.make_bundles(seeds, cfg, dev, trials)
            grid.append({"task": task, "layout": layout, "cfg": cfg, "dev": dev, "bundles": bundles})
    return grid


def expression_features(dev: dict[str, np.ndarray], family: str) -> tuple[np.ndarray, list[str]]:
    sample = dev["sample_morphogen"]
    distractor = dev["distractor_morphogen"]
    sinus = dev["sinusoidal_expression"]
    if family == "expr_signed_2":
        return np.column_stack([np.ones_like(sample), sample - distractor]), ["bias", "sample_minus_distractor"]
    if family == "expr_signed_3":
        return np.column_stack([np.ones_like(sample), sample, distractor]), ["bias", "sample", "distractor"]
    if family == "expr_signed_4":
        return np.column_stack([np.ones_like(sample), sample, distractor, sinus]), list(pg.FEATURE_NAMES)
    raise ValueError(family)


def constrain_expression(raw: np.ndarray, family: str) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    if family == "expr_signed_2":
        return np.asarray([raw[0], abs(raw[1])], dtype=np.float64)
    if family == "expr_signed_3":
        return np.asarray([raw[0], abs(raw[1]), -abs(raw[2])], dtype=np.float64)
    if family == "expr_signed_4":
        return np.asarray([raw[0], abs(raw[1]), -abs(raw[2]), raw[3]], dtype=np.float64)
    raise ValueError(family)


def expression_gate(dev: dict[str, np.ndarray], family: str, raw: np.ndarray) -> np.ndarray:
    feats, _ = expression_features(dev, family)
    return pg.sigmoid(feats @ constrain_expression(raw, family))


def fixed_coordinate_gate(dev: dict[str, np.ndarray], raw: np.ndarray) -> np.ndarray:
    x = dev["position"]
    basis = np.column_stack(
        [
            np.ones_like(x),
            x,
            0.5 * (3.0 * x**2 - 1.0),
            0.5 * (5.0 * x**3 - 3.0 * x),
            (35.0 * x**4 - 30.0 * x**2 + 3.0) / 8.0,
        ]
    )
    return pg.sigmoid(basis @ np.asarray(raw, dtype=np.float64))


def fixed_sinusoidal_gate(dev: dict[str, np.ndarray], raw: np.ndarray) -> np.ndarray:
    x = dev["position"]
    phase = math.pi * (x + 1.0)
    basis = np.column_stack(
        [
            np.ones_like(x),
            np.sin(phase),
            np.cos(phase),
            np.sin(2.0 * phase),
            np.cos(2.0 * phase),
            np.sin(3.0 * phase),
            np.cos(3.0 * phase),
        ]
    )
    return pg.sigmoid(basis @ np.asarray(raw, dtype=np.float64))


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


def fixed_random_smooth_gate(n: int, rng: np.random.Generator) -> np.ndarray:
    field = smooth_noise(rng, n, float(rng.uniform(2.0, 18.0)))
    bias = float(rng.uniform(-1.5, 2.2))
    amp = float(rng.uniform(0.6, 5.8))
    if rng.random() < 0.5:
        field = -field
    return pg.sigmoid(bias + amp * field)


def metrics_for_gate(grid: list[dict], gate_for_item) -> tuple[dict[str, float], list[dict]]:
    rows = []
    for item in grid:
        gates = gate_for_item(item)
        for bundle in item["bundles"]:
            train = pg.simulate(bundle.train_inputs, bundle.reservoir, gates, item["cfg"])
            test = pg.simulate(bundle.test_inputs, bundle.reservoir, gates, item["cfg"])
            rows.append(
                {
                    "layout": item["layout"]["name"],
                    "task": item["task"]["name"],
                    "seed": bundle.seed,
                    "readout_accuracy": pg.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, item["cfg"]),
                    "prequery_class_separation": pg.class_separation(
                        test["prequery_state"], bundle.test_labels, item["cfg"].n_classes
                    ),
                    "cue_to_prequery_cosine_retention": pg.cosine_retention(test["early_state"], test["prequery_state"]),
                    "final_fast_weight_energy": float(test["fast_energy"][-1]),
                    "gate_mean": float(np.mean(gates)),
                    "gate_std": float(np.std(gates)),
                }
            )
    aggregate = {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
            "gate_mean",
            "gate_std",
        )
    }
    return aggregate, rows


def fitness_from_metrics(metrics: dict[str, float], gate_values: np.ndarray, weights: np.ndarray | None = None) -> float:
    mean_gate = float(np.mean(gate_values))
    std_gate = float(np.std(gate_values))
    boundary_penalty = max(0.0, 0.08 - mean_gate) + max(0.0, mean_gate - 0.88)
    variance_penalty = max(0.0, 0.08 - std_gate)
    weight_penalty = 0.0 if weights is None else 0.0004 * float(np.mean(np.square(weights)))
    return (
        metrics["readout_accuracy"]
        + 0.035 * math.tanh(metrics["prequery_class_separation"] / 2.0)
        + 0.008 * metrics["cue_to_prequery_cosine_retention"]
        - 0.25 * boundary_penalty
        - 0.25 * variance_penalty
        - weight_penalty
    )


def search_expression_family(
    family: str,
    grid: list[dict],
    seed: int,
    random_candidates: int,
    generations: int,
    population: int,
) -> dict:
    rng = np.random.default_rng(seed)
    dim = expression_features(grid[0]["dev"], family)[0].shape[1]
    candidates = [np.zeros(dim), rng.normal(0.0, 1.2, size=dim)]
    if family == "expr_signed_2":
        candidates.append(np.asarray([1.5, 4.0]))
    elif family == "expr_signed_3":
        candidates.append(np.asarray([1.4, 4.0, 3.5]))
    else:
        candidates.append(np.asarray([1.4, 4.0, 3.5, 0.0]))
    while len(candidates) < random_candidates:
        candidates.append(rng.normal(0.0, rng.choice([0.9, 1.8, 3.0]), size=dim))

    best_raw = candidates[0].copy()
    best_f = -1e9
    scored = []
    evals = 0

    def score(raw: np.ndarray) -> tuple[float, dict[str, float]]:
        raw = np.clip(raw, -8.0, 8.0)
        metrics, _ = metrics_for_gate(grid, lambda item: expression_gate(item["dev"], family, raw))
        gates = np.concatenate([expression_gate(item["dev"], family, raw) for item in grid])
        return fitness_from_metrics(metrics, gates, constrain_expression(raw, family)), metrics

    for cand in candidates:
        f, metrics = score(cand)
        evals += 1
        scored.append((f, cand.copy(), metrics))
        if f > best_f:
            best_f, best_raw = f, cand.copy()
    scored.sort(key=lambda item: item[0], reverse=True)
    elite_n = max(2, population // 4)
    mean = np.mean([raw for _, raw, _ in scored[:elite_n]], axis=0)
    sigma = np.full(dim, 1.1)
    trace = [{"generation": 0, "evaluations": evals, "best_fitness": float(best_f)}]

    for generation in range(generations):
        gen_scored = []
        pop = rng.normal(mean, sigma, size=(population, dim))
        pop[0] = best_raw
        for cand in pop:
            cand = np.clip(cand, -8.0, 8.0)
            f, metrics = score(cand)
            evals += 1
            gen_scored.append((f, cand.copy(), metrics))
            if f > best_f:
                best_f, best_raw = f, cand.copy()
        gen_scored.sort(key=lambda item: item[0], reverse=True)
        elites = np.asarray([raw for _, raw, _ in gen_scored[:elite_n]])
        mean = 0.70 * np.mean(elites, axis=0) + 0.30 * best_raw
        sigma = np.maximum(0.20, 0.70 * sigma + 0.30 * np.std(elites, axis=0))
        trace.append({"generation": generation + 1, "evaluations": evals, "best_fitness": float(best_f)})

    final_metrics, _ = metrics_for_gate(grid, lambda item: expression_gate(item["dev"], family, best_raw))
    _, feature_names = expression_features(grid[0]["dev"], family)
    return {
        "family": family,
        "feature_names": feature_names,
        "parameter_count": dim,
        "raw_weights": best_raw.tolist(),
        "constrained_weights": constrain_expression(best_raw, family).tolist(),
        "search_metrics": final_metrics,
        "best_fitness": float(best_f),
        "evaluations": evals,
        "optimizer_trace": trace,
    }


def search_fixed_parametric(
    family: str,
    grid: list[dict],
    seed: int,
    candidates: int,
) -> dict:
    rng = np.random.default_rng(seed)
    dim = 5 if family == "fixed_coordinate" else 7
    gate_fn = fixed_coordinate_gate if family == "fixed_coordinate" else fixed_sinusoidal_gate
    best = None
    top = []
    for idx in range(candidates):
        if idx == 0:
            raw = np.zeros(dim)
        else:
            raw = rng.normal(0.0, rng.choice([0.8, 1.8, 3.2]), size=dim)
        metrics, _ = metrics_for_gate(grid, lambda item, raw=raw: gate_fn(item["dev"], raw))
        gates = np.concatenate([gate_fn(item["dev"], raw) for item in grid])
        fitness = fitness_from_metrics(metrics, gates, raw)
        row = {"candidate_index": idx, "fitness": float(fitness), "weights": raw.tolist(), "search_metrics": metrics}
        top.append(row)
        if best is None or row["fitness"] > best["fitness"]:
            best = row
    top.sort(key=lambda row: row["fitness"], reverse=True)
    return {"family": family, "parameter_count": dim, "selected": best, "top_candidates": top[:10]}


def search_random_smooth(grid: list[dict], seed: int, candidates: int) -> dict:
    rng = np.random.default_rng(seed)
    n = grid[0]["cfg"].n_neurons
    best = None
    top = []
    for idx in range(candidates):
        gates = fixed_random_smooth_gate(n, rng)
        metrics, _ = metrics_for_gate(grid, lambda item, gates=gates: gates)
        fitness = fitness_from_metrics(metrics, gates)
        row = {
            "candidate_index": idx,
            "fitness": float(fitness),
            "gate": gates.tolist(),
            "search_metrics": metrics,
        }
        top.append(row)
        if best is None or row["fitness"] > best["fitness"]:
            best = row
    top.sort(key=lambda row: row["fitness"], reverse=True)
    return {"family": "fixed_random_smooth", "selected": best, "top_candidates": top[:10]}


def evaluate_conditions(conditions: dict[str, callable], grid: list[dict]) -> tuple[dict, list[dict]]:
    per_key = {}
    for condition, gate_for_item in conditions.items():
        _, rows = metrics_for_gate(grid, gate_for_item)
        for row in rows:
            key = (row["task"], row["layout"], row["seed"])
            per_key.setdefault(key, {"task": row["task"], "layout": row["layout"], "seed": row["seed"], "conditions": {}})
            per_key[key]["conditions"][condition] = row

    per_seed = sorted(per_key.values(), key=lambda row: (row["task"], row["layout"], row["seed"]))
    aggregate = {}
    for condition in conditions:
        cond_rows = [row["conditions"][condition] for row in per_seed]
        aggregate[condition] = {}
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
            "gate_mean",
            "gate_std",
        ):
            aggregate[condition][metric] = summarize([row[metric] for row in cond_rows])
        aggregate[condition]["layout_accuracy"] = {
            layout["name"]: summarize(
                [row["readout_accuracy"] for row in cond_rows if row["layout"] == layout["name"]]
            )
            for layout in LAYOUTS
        }
        aggregate[condition]["task_accuracy"] = {
            task["name"]: summarize([row["readout_accuracy"] for row in cond_rows if row["task"] == task["name"]])
            for task in TASKS
        }
    return aggregate, per_seed


def paired_deltas(per_seed: list[dict], lead: str, conditions: list[str]) -> dict:
    out = {}
    for condition in conditions:
        if condition == lead:
            continue
        deltas = np.asarray(
            [
                row["conditions"][lead]["readout_accuracy"] - row["conditions"][condition]["readout_accuracy"]
                for row in per_seed
            ],
            dtype=np.float64,
        )
        out[f"{lead}_minus_{condition}"] = {
            "mean_delta": float(np.mean(deltas)),
            "std_delta": float(np.std(deltas, ddof=1)) if deltas.size > 1 else 0.0,
            "wins": int(np.sum(deltas > 0.0)),
            "losses": int(np.sum(deltas < 0.0)),
            "ties": int(np.sum(deltas == 0.0)),
            "n": int(deltas.size),
        }
    return out


def write_csvs(payload: dict) -> None:
    with (RESULTS / "condition_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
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
        for condition, metrics in payload["validation_aggregate"].items():
            writer.writerow(
                {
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

    with (RESULTS / "per_seed_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task",
                "layout",
                "seed",
                "condition",
                "readout_accuracy",
                "prequery_class_separation",
                "cue_to_prequery_cosine_retention",
                "final_fast_weight_energy",
                "gate_mean",
                "gate_std",
            ],
        )
        writer.writeheader()
        for row in payload["validation_per_seed"]:
            for condition, metrics in sorted(row["conditions"].items()):
                writer.writerow({"task": row["task"], "layout": row["layout"], "seed": row["seed"], "condition": condition, **metrics})

    with (RESULTS / "paired_deltas.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["comparison", "mean_delta", "std_delta", "wins", "losses", "ties", "n"])
        writer.writeheader()
        for comparison, row in payload["paired_accuracy_deltas"].items():
            writer.writerow({"comparison": comparison, **row})

    with (RESULTS / "selected_rules.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "family", "parameters", "search_accuracy", "search_fitness"])
        writer.writeheader()
        selected = payload["selected_expression_rule"]
        writer.writerow(
            {
                "condition": "shared_expression_rule",
                "family": selected["family"],
                "parameters": json.dumps([round(float(x), 6) for x in selected["constrained_weights"]]),
                "search_accuracy": selected["search_metrics"]["readout_accuracy"],
                "search_fitness": selected["best_fitness"],
            }
        )
        for name, baseline in payload["fixed_baselines"].items():
            writer.writerow(
                {
                    "condition": name,
                    "family": baseline["family"],
                    "parameters": json.dumps(baseline["selected"].get("weights", baseline["selected"].get("gate"))),
                    "search_accuracy": baseline["selected"]["search_metrics"]["readout_accuracy"],
                    "search_fitness": baseline["selected"]["fitness"],
                }
            )


def write_report(payload: dict) -> None:
    agg = payload["validation_aggregate"]
    lead = "shared_expression_rule"
    fixed = ["fixed_coordinate", "fixed_sinusoidal", "fixed_random_smooth"]
    strongest_fixed = max(fixed, key=lambda condition: agg[condition]["readout_accuracy"]["mean"])
    lead_acc = agg[lead]["readout_accuracy"]["mean"]
    fixed_acc = agg[strongest_fixed]["readout_accuracy"]["mean"]
    shuffled_acc = agg["shuffled_expression"]["readout_accuracy"]["mean"]
    hom_acc = agg["homogeneous_mean"]["readout_accuracy"]["mean"]
    selected = payload["selected_expression_rule"]

    lines = [
        "# Phase 3 Layout Meta-Test",
        "",
        "Question: do expression-style gates help when the developmental layout changes across seeds/tasks, in a setup where semantic sample/distractor morphogen centers shift but fixed positional gates cannot observe those shifted fields?",
        "",
        "## Setup",
        "",
        f"- Layouts: {len(LAYOUTS)} shifted morphogen layouts (`{', '.join(layout['name'] for layout in LAYOUTS)}`).",
        f"- Task regimes: {len(TASKS)} (`{', '.join(task['name'] for task in TASKS)}`).",
        f"- Reservoir size: {payload['args']['n_neurons']} neurons.",
        f"- Search grid: {payload['args']['search_seeds']} seeds x {payload['args']['search_trials']} trials per layout/task.",
        f"- Validation grid: {payload['args']['validation_seeds']} seeds x {payload['args']['test_trials']} trials per layout/task = {payload['validation_cells']} layout-task-seed cells.",
        "- Expression condition: one compact signed rule with shared coefficients, re-evaluated on each layout's sample/distractor morphogen fields.",
        "- Fixed controls: coordinate polynomial, sinusoidal basis, and smooth random field gates shared over position, so they do not know where semantic fields moved.",
        "",
        "## Main Results",
        "",
        "| Condition | Accuracy | Sep | Retention | Gate mean | Gate std |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition, metrics in sorted(agg.items(), key=lambda item: item[1]["readout_accuracy"]["mean"], reverse=True):
        lines.append(
            f"| `{condition}` | {metrics['readout_accuracy']['mean']:.3f} +/- {metrics['readout_accuracy']['std']:.3f} | "
            f"{metrics['prequery_class_separation']['mean']:.3f} | "
            f"{metrics['cue_to_prequery_cosine_retention']['mean']:.3f} | "
            f"{metrics['gate_mean']['mean']:.3f} | {metrics['gate_std']['mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Selected Rules",
            "",
            f"- Expression family: `{selected['family']}` with features {', '.join('`' + x + '`' for x in selected['feature_names'])}.",
            f"- Expression weights: `{[round(float(x), 4) for x in selected['constrained_weights']]}`.",
            f"- Delta vs strongest fixed control (`{strongest_fixed}`): {lead_acc - fixed_acc:+.3f}.",
            f"- Delta vs homogeneous mean: {lead_acc - hom_acc:+.3f}.",
            f"- Delta vs shuffled expression: {lead_acc - shuffled_acc:+.3f}.",
            "",
            "## Layout Accuracy",
            "",
            "| Layout | Expression | Fixed coord | Fixed sinus | Random smooth |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for layout in LAYOUTS:
        name = layout["name"]
        lines.append(
            f"| `{name}` | {agg[lead]['layout_accuracy'][name]['mean']:.3f} | "
            f"{agg['fixed_coordinate']['layout_accuracy'][name]['mean']:.3f} | "
            f"{agg['fixed_sinusoidal']['layout_accuracy'][name]['mean']:.3f} | "
            f"{agg['fixed_random_smooth']['layout_accuracy'][name]['mean']:.3f} |"
        )

    lines.extend(["", "## Task Accuracy", "", "| Task | Expression | Best fixed control |", "|---|---:|---:|"])
    for task in TASKS:
        name = task["name"]
        lines.append(f"| `{name}` | {agg[lead]['task_accuracy'][name]['mean']:.3f} | {agg[strongest_fixed]['task_accuracy'][name]['mean']:.3f} |")

    lines.extend(["", "## Interpretation", ""])
    if lead_acc > fixed_acc + 0.01 and lead_acc > hom_acc + 0.01 and lead_acc > shuffled_acc + 0.01:
        lines.append("This is positive evidence for expression semantics in the strongest layout-shift setup: the shared expression rule transfers by following the moved morphogen fields and beats the best fixed positional control.")
    elif lead_acc >= fixed_acc - 0.002:
        lines.append("Expression semantics are competitive but not decisive here. Even when morphogen centers move, fixed positional smoothness is close enough that the result should be framed as weak or mixed evidence, not a clean requirement for expression-aware gates.")
    else:
        lines.append("This does not support the strong expression-semantics claim. A fixed positional control beats the morphogen-aware rule despite the layout shifts.")

    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `results/layout_meta_results.json`: full payload.",
            "- `results/condition_summary.csv`: aggregate condition metrics.",
            "- `results/per_seed_metrics.csv`: task/layout/seed/condition rows.",
            "- `results/selected_rules.csv`: selected expression and fixed-control parameters.",
            "- `results/paired_deltas.csv`: paired accuracy deltas.",
            "",
            f"Runtime: {payload['runtime_seconds']:.2f} seconds.",
        ]
    )
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=20260524)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--n-neurons", type=int, default=40)
    p.add_argument("--search-seeds", type=int, default=2)
    p.add_argument("--validation-seeds", type=int, default=6)
    p.add_argument("--search-trials", type=int, default=48)
    p.add_argument("--test-trials", type=int, default=120)
    p.add_argument("--expression-candidates", type=int, default=6)
    p.add_argument("--generations", type=int, default=1)
    p.add_argument("--population", type=int, default=4)
    p.add_argument("--fixed-candidates", type=int, default=10)
    p.add_argument("--random-smooth-candidates", type=int, default=14)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.n_neurons = 24
        args.search_seeds = 2
        args.validation_seeds = 2
        args.search_trials = 24
        args.test_trials = 40
        args.expression_candidates = 3
        args.generations = 1
        args.population = 2
        args.fixed_candidates = 3
        args.random_smooth_candidates = 4

    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    search_grid = make_eval_grid(tuple(range(args.search_seeds)), args.search_trials, args.n_neurons)
    validation_grid = make_eval_grid(tuple(range(args.validation_seeds)), args.test_trials, args.n_neurons)

    expression_searches = [
        search_expression_family(
            family,
            search_grid,
            args.seed + 101 * i,
            args.expression_candidates,
            args.generations,
            args.population,
        )
        for i, family in enumerate(EXPRESSION_FAMILIES)
    ]
    selected_expression = max(
        expression_searches,
        key=lambda row: (row["search_metrics"]["readout_accuracy"], row["search_metrics"]["prequery_class_separation"]),
    )

    fixed_coordinate = search_fixed_parametric("fixed_coordinate", search_grid, args.seed + 10_000, args.fixed_candidates)
    fixed_sinusoidal = search_fixed_parametric("fixed_sinusoidal", search_grid, args.seed + 20_000, args.fixed_candidates)
    fixed_random = search_random_smooth(search_grid, args.seed + 30_000, args.random_smooth_candidates)

    rng = np.random.default_rng(args.seed + 40_000)
    shuffled_by_layout = {}
    homogeneous_by_layout = {}
    for item in validation_grid:
        layout = item["layout"]["name"]
        if layout not in shuffled_by_layout:
            gates = expression_gate(item["dev"], selected_expression["family"], np.asarray(selected_expression["raw_weights"]))
            shuffled = gates.copy()
            rng.shuffle(shuffled)
            shuffled_by_layout[layout] = shuffled
            homogeneous_by_layout[layout] = np.full_like(gates, float(np.mean(gates)))

    coord_weights = np.asarray(fixed_coordinate["selected"]["weights"], dtype=np.float64)
    sinus_weights = np.asarray(fixed_sinusoidal["selected"]["weights"], dtype=np.float64)
    random_gates = np.asarray(fixed_random["selected"]["gate"], dtype=np.float64)
    expr_raw = np.asarray(selected_expression["raw_weights"], dtype=np.float64)

    conditions = {
        "shared_expression_rule": lambda item: expression_gate(item["dev"], selected_expression["family"], expr_raw),
        "fixed_coordinate": lambda item: fixed_coordinate_gate(item["dev"], coord_weights),
        "fixed_sinusoidal": lambda item: fixed_sinusoidal_gate(item["dev"], sinus_weights),
        "fixed_random_smooth": lambda item: random_gates,
        "homogeneous_mean": lambda item: homogeneous_by_layout[item["layout"]["name"]],
        "shuffled_expression": lambda item: shuffled_by_layout[item["layout"]["name"]],
        "no_plasticity": lambda item: np.zeros(item["cfg"].n_neurons, dtype=np.float64),
    }
    aggregate, per_seed = evaluate_conditions(conditions, validation_grid)
    paired = paired_deltas(per_seed, "shared_expression_rule", list(conditions))

    payload = {
        "args": vars(args),
        "layouts": list(LAYOUTS),
        "tasks": list(TASKS),
        "validation_cells": len(LAYOUTS) * len(TASKS) * args.validation_seeds,
        "expression_searches": expression_searches,
        "selected_expression_rule": selected_expression,
        "fixed_baselines": {
            "fixed_coordinate": fixed_coordinate,
            "fixed_sinusoidal": fixed_sinusoidal,
            "fixed_random_smooth": fixed_random,
        },
        "validation_aggregate": aggregate,
        "validation_per_seed": per_seed,
        "paired_accuracy_deltas": paired,
        "runtime_seconds": time.perf_counter() - t0,
    }
    (RESULTS / "layout_meta_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csvs(payload)
    write_report(payload)
    print(f"Done in {payload['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
