#!/usr/bin/env python3
"""Constructive developmental-constraint sweep for expression gates.

This asks whether an expression-specific story survives stricter constraints
that arbitrary smooth positional gates should not get for free: signed
regulatory coefficients, low parameter count, and one shared coefficient set
used across shifted morphogen layouts.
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
SRC = ROOT / "experiments" / "prototypes"
OUT = ROOT / "results" / "sweeps" / "phase2_constructive_developmental_constraints"
RESULTS = OUT / "results"

sys.path.insert(0, str(SRC))
import run_plasticity_gate_search as base  # noqa: E402


LAYOUTS = (
    {"name": "canonical", "sample_shift": 0.00, "distractor_shift": 0.00, "sin_phase": 0.00},
    {"name": "left_shifted", "sample_shift": -0.18, "distractor_shift": -0.12, "sin_phase": 0.35},
    {"name": "right_shifted", "sample_shift": 0.16, "distractor_shift": 0.14, "sin_phase": -0.30},
)


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def shifted_development(n: int, layout: dict) -> dict[str, np.ndarray]:
    x = np.linspace(-1.0, 1.0, n)
    sample = np.exp(-((x + 0.58 - layout["sample_shift"]) / 0.34) ** 2)
    distractor = np.exp(-((x - 0.28 - layout["distractor_shift"]) / 0.38) ** 2)
    sinusoidal = np.sin(2.5 * math.pi * (x + 1.0) + layout["sin_phase"])
    features = np.column_stack([np.ones(n), sample, distractor, sinusoidal])
    return {
        "position": x,
        "sample_morphogen": sample,
        "distractor_morphogen": distractor,
        "sinusoidal_expression": sinusoidal,
        "features": features,
    }


def feature_matrix(dev: dict[str, np.ndarray], family: str) -> tuple[np.ndarray, list[str]]:
    sample = dev["sample_morphogen"]
    distractor = dev["distractor_morphogen"]
    sinus = dev["sinusoidal_expression"]
    if family == "signed_2param":
        return np.column_stack([np.ones_like(sample), sample - distractor]), ["bias", "sample_minus_distractor"]
    if family == "signed_3param":
        return np.column_stack([np.ones_like(sample), sample, distractor]), ["bias", "sample", "distractor"]
    if family == "signed_4param":
        return dev["features"], list(base.FEATURE_NAMES)
    if family == "shared_morphogen5":
        return (
            np.column_stack([np.ones_like(sample), sample, distractor, sample * distractor, sinus]),
            ["bias", "sample", "distractor", "sample_times_distractor", "sinusoidal"],
        )
    raise ValueError(f"unknown family {family!r}")


def constrained_weights(raw: np.ndarray, family: str) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    if family == "signed_2param":
        return np.asarray([raw[0], abs(raw[1])], dtype=np.float64)
    if family == "signed_3param":
        return np.asarray([raw[0], abs(raw[1]), -abs(raw[2])], dtype=np.float64)
    if family == "signed_4param":
        return np.asarray([raw[0], abs(raw[1]), -abs(raw[2]), raw[3]], dtype=np.float64)
    if family == "shared_morphogen5":
        return np.asarray([raw[0], abs(raw[1]), -abs(raw[2]), raw[3], raw[4]], dtype=np.float64)
    raise ValueError(f"unknown family {family!r}")


def gates_for_expression(devs: dict[str, dict[str, np.ndarray]], family: str, raw: np.ndarray) -> dict[str, np.ndarray]:
    weights = constrained_weights(raw, family)
    out = {}
    for layout, dev in devs.items():
        feats, _ = feature_matrix(dev, family)
        out[layout] = base.sigmoid(feats @ weights)
    return out


def gate_summary(gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float]:
    return base.gate_summary(gates, dev) | {
        "active_fraction_gt_0p5": float(np.mean(gates > 0.5)),
        "gate_l1": float(np.sum(np.abs(gates))),
    }


def make_layout_bundles(
    layouts: tuple[dict, ...],
    seeds: tuple[int, ...],
    cfg: base.Config,
    test_trials: int,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, list[base.TaskBundle]]]:
    devs = {layout["name"]: shifted_development(cfg.n_neurons, layout) for layout in layouts}
    bundles = {
        name: base.make_bundles(seeds, cfg, dev, test_trials)
        for name, dev in devs.items()
    }
    return devs, bundles


def per_layout_metrics(
    gates_by_layout: dict[str, np.ndarray],
    bundles_by_layout: dict[str, list[base.TaskBundle]],
    cfg: base.Config,
) -> tuple[dict[str, float], list[dict]]:
    rows = []
    for layout, bundles in bundles_by_layout.items():
        gates = gates_by_layout[layout]
        for bundle in bundles:
            train = base.simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
            test = base.simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
            rows.append(
                {
                    "layout": layout,
                    "seed": bundle.seed,
                    "readout_accuracy": base.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg),
                    "prequery_class_separation": base.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes),
                    "cue_to_prequery_cosine_retention": base.cosine_retention(test["early_state"], test["prequery_state"]),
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
        )
    }
    return aggregate, rows


def expression_fitness(
    raw: np.ndarray,
    family: str,
    devs: dict[str, dict[str, np.ndarray]],
    bundles: dict[str, list[base.TaskBundle]],
    cfg: base.Config,
) -> float:
    gates = gates_for_expression(devs, family, raw)
    metrics, _ = per_layout_metrics(gates, bundles, cfg)
    all_gates = np.concatenate(list(gates.values()))
    mean_gate = float(np.mean(all_gates))
    std_gate = float(np.std(all_gates))
    boundary_penalty = max(0.0, 0.07 - mean_gate) + max(0.0, mean_gate - 0.86)
    variance_penalty = max(0.0, 0.10 - std_gate)
    weight_penalty = 0.00045 * float(np.mean(constrained_weights(raw, family) ** 2))
    return (
        metrics["readout_accuracy"]
        + 0.045 * math.tanh(metrics["prequery_class_separation"] / 2.0)
        + 0.010 * metrics["cue_to_prequery_cosine_retention"]
        - 0.30 * boundary_penalty
        - 0.30 * variance_penalty
        - weight_penalty
    )


def search_expression_family(
    family: str,
    devs: dict[str, dict[str, np.ndarray]],
    bundles: dict[str, list[base.TaskBundle]],
    cfg: base.Config,
    seed: int,
    random_candidates: int,
    generations: int,
    population: int,
) -> dict:
    rng = np.random.default_rng(seed)
    dim = feature_matrix(next(iter(devs.values())), family)[0].shape[1]
    candidates = [np.zeros(dim), rng.normal(0.0, 1.0, size=dim)]
    if family == "signed_2param":
        candidates.append(np.asarray([-0.2, 4.0]))
    elif family == "signed_3param":
        candidates.append(np.asarray([-0.1, 4.5, 3.0]))
    elif family == "signed_4param":
        candidates.append(np.asarray([-0.06, 5.28, 2.59, -1.38]))
    else:
        candidates.append(np.asarray([-0.1, 4.5, 3.0, 0.0, -1.0]))
    while len(candidates) < random_candidates:
        candidates.append(rng.normal(0.0, rng.choice([0.8, 1.6, 2.8]), size=dim))

    scored = []
    best_raw = candidates[0].copy()
    best_f = -1e9
    evals = 0
    for cand in candidates:
        cand = np.clip(cand, -8.0, 8.0)
        f = expression_fitness(cand, family, devs, bundles, cfg)
        evals += 1
        scored.append((f, cand.copy()))
        if f > best_f:
            best_f, best_raw = f, cand.copy()
    scored.sort(key=lambda item: item[0], reverse=True)
    elite_n = max(2, population // 4)
    mean = np.mean([w for _, w in scored[:elite_n]], axis=0)
    sigma = np.full(dim, 1.2)
    trace = [{"generation": 0, "evaluations": evals, "best_fitness": float(best_f)}]

    for generation in range(generations):
        gen_scored = []
        pop = rng.normal(mean, sigma, size=(population, dim))
        pop[0] = best_raw
        for cand in pop:
            cand = np.clip(cand, -8.0, 8.0)
            f = expression_fitness(cand, family, devs, bundles, cfg)
            evals += 1
            gen_scored.append((f, cand.copy()))
            if f > best_f:
                best_f, best_raw = f, cand.copy()
        gen_scored.sort(key=lambda item: item[0], reverse=True)
        elites = np.asarray([w for _, w in gen_scored[:elite_n]])
        mean = 0.70 * np.mean(elites, axis=0) + 0.30 * best_raw
        sigma = np.maximum(0.18, 0.70 * sigma + 0.30 * np.std(elites, axis=0))
        trace.append({"generation": generation + 1, "evaluations": evals, "best_fitness": float(best_f)})

    gates = gates_for_expression(devs, family, best_raw)
    search_metrics, _ = per_layout_metrics(gates, bundles, cfg)
    _, names = feature_matrix(next(iter(devs.values())), family)
    return {
        "family": family,
        "parameter_count": dim,
        "feature_names": names,
        "raw_weights": best_raw.tolist(),
        "constrained_weights": constrained_weights(best_raw, family).tolist(),
        "best_fitness": float(best_f),
        "search_metrics": search_metrics,
        "evaluations": evals,
        "optimizer_trace": trace,
    }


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


def random_smooth_gate(reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    field = smooth_noise(rng, reference.shape[0], float(rng.uniform(2.0, 16.0)))
    if rng.random() < 0.55:
        order = np.argsort(field)
        out = np.empty_like(reference)
        out[order] = np.sort(reference)
        return out
    return np.clip(float(np.mean(reference)) + float(np.std(reference)) * field, 0.0, 1.0)


def select_random_baseline(
    name: str,
    reference_by_layout: dict[str, np.ndarray],
    bundles: dict[str, list[base.TaskBundle]],
    cfg: base.Config,
    seed: int,
    pool: int,
    shared_position: bool,
) -> dict:
    rng = np.random.default_rng(seed)
    best = None
    scores = []
    layout_names = list(reference_by_layout)
    for idx in range(pool):
        if shared_position:
            shared = random_smooth_gate(reference_by_layout[layout_names[0]], rng)
            gates = {layout: shared for layout in layout_names}
        else:
            gates = {layout: random_smooth_gate(reference_by_layout[layout], rng) for layout in layout_names}
        metrics, _ = per_layout_metrics(gates, bundles, cfg)
        score = metrics["readout_accuracy"]
        scores.append((score, idx))
        if best is None or score > best["selection_accuracy"]:
            best = {
                "condition": name,
                "index": idx,
                "selection_accuracy": float(score),
                "selection_metrics": metrics,
                "gates": {layout: gates[layout].copy() for layout in layout_names},
            }
    scores.sort(reverse=True)
    return best | {
        "pool": pool,
        "shared_position": shared_position,
        "top_selection_scores": [
            {"rank": rank + 1, "candidate_index": idx, "accuracy": float(score)}
            for rank, (score, idx) in enumerate(scores[:10])
        ],
    }


def evaluate_conditions(
    conditions: dict[str, dict[str, np.ndarray]],
    devs: dict[str, dict[str, np.ndarray]],
    bundles: dict[str, list[base.TaskBundle]],
    cfg: base.Config,
) -> tuple[dict, list[dict]]:
    per_seed = {}
    for condition, gates in conditions.items():
        _, rows = per_layout_metrics(gates, bundles, cfg)
        for row in rows:
            key = (row["layout"], row["seed"])
            per_seed.setdefault(key, {"layout": row["layout"], "seed": row["seed"], "conditions": {}})
            per_seed[key]["conditions"][condition] = row

    aggregate = {}
    for condition in conditions:
        aggregate[condition] = {}
        cond_rows = [r["conditions"][condition] for r in per_seed.values()]
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
            "gate_mean",
            "gate_std",
        ):
            aggregate[condition][metric] = summarize([r[metric] for r in cond_rows])
        layout_rows = {}
        for layout in devs:
            layout_cond = [r["conditions"][condition] for r in per_seed.values() if r["layout"] == layout]
            layout_rows[layout] = summarize([r["readout_accuracy"] for r in layout_cond])
        aggregate[condition]["layout_accuracy"] = layout_rows
    return aggregate, sorted(per_seed.values(), key=lambda r: (r["layout"], r["seed"]))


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
    summary_rows = []
    for condition, metrics in payload["validation_aggregate"].items():
        summary_rows.append(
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
    with (RESULTS / "validation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with (RESULTS / "validation_per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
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
                writer.writerow({"layout": row["layout"], "seed": row["seed"], "condition": condition, **metrics})

    with (RESULTS / "selected_rules.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "family",
                "parameter_count",
                "weights",
                "search_accuracy",
                "search_separation",
                "evaluations",
                "selected",
            ],
        )
        writer.writeheader()
        for rule in payload["expression_searches"]:
            writer.writerow(
                {
                    "family": rule["family"],
                    "parameter_count": rule["parameter_count"],
                    "weights": json.dumps([round(float(x), 6) for x in rule["constrained_weights"]]),
                    "search_accuracy": rule["search_metrics"]["readout_accuracy"],
                    "search_separation": rule["search_metrics"]["prequery_class_separation"],
                    "evaluations": rule["evaluations"],
                    "selected": rule["family"] == payload["selected_expression_rule"]["family"],
                }
            )

    with (RESULTS / "paired_deltas.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["comparison", "mean_delta", "std_delta", "wins", "losses", "ties", "n"])
        writer.writeheader()
        for name, row in payload["paired_accuracy_deltas"].items():
            writer.writerow({"comparison": name, **row})


def write_report(payload: dict) -> None:
    agg = payload["validation_aggregate"]
    selected = payload["selected_expression_rule"]
    lead = "shared_expression_constraints"
    strongest_random = max(
        ("best_random_shared_position", "best_random_per_layout_large_budget"),
        key=lambda c: agg[c]["readout_accuracy"]["mean"],
    )
    lead_acc = agg[lead]["readout_accuracy"]["mean"]
    rand_acc = agg[strongest_random]["readout_accuracy"]["mean"]
    hom_acc = agg["homogeneous_mean"]["readout_accuracy"]["mean"]
    shuf_acc = agg["shuffled_expression"]["readout_accuracy"]["mean"]
    positional_enough = rand_acc >= lead_acc - 0.002
    lines = [
        "# Phase 2 Constructive Developmental Constraints",
        "",
        "Question: can the expression-specific story be strengthened by requiring compact, signed regulatory rules shared across shifted developmental layouts?",
        "",
        "## Setup",
        "",
        f"- Layouts: {', '.join('`' + layout['name'] + '`' for layout in LAYOUTS)}.",
        f"- Expression families: signed 2-, 3-, 4-, and 5-parameter rules with shared coefficients across all layouts.",
        f"- Search budget per expression family: {payload['args']['expression_random_candidates']} random candidates plus {payload['args']['generations']} ES generations x {payload['args']['population']} population.",
        f"- Random smooth baselines: shared positional best-of-{payload['args']['random_shared_pool']} and per-layout best-of-{payload['args']['random_per_layout_pool']} with larger budget.",
        f"- Validation: {payload['args']['validation_seeds']} seeds x {payload['args']['test_trials']} trials per layout.",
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
            "## Selected Expression Rule",
            "",
            f"- Family: `{selected['family']}` ({selected['parameter_count']} parameters).",
            f"- Features: {', '.join('`' + name + '`' for name in selected['feature_names'])}.",
            f"- Signed/shared weights: `{[round(float(x), 4) for x in selected['constrained_weights']]}`.",
            f"- Validation delta vs homogeneous mean: {lead_acc - hom_acc:+.3f}.",
            f"- Validation delta vs shuffled expression: {lead_acc - shuf_acc:+.3f}.",
            f"- Validation delta vs strongest random smooth baseline (`{strongest_random}`): {lead_acc - rand_acc:+.3f}.",
            "",
            "## Layout Accuracy",
            "",
            "| Layout | Expression | Shared random | Per-layout random |",
            "|---|---:|---:|---:|",
        ]
    )
    for layout in payload["dev_layouts"]:
        lines.append(
            f"| `{layout}` | {agg[lead]['layout_accuracy'][layout]['mean']:.3f} | "
            f"{agg['best_random_shared_position']['layout_accuracy'][layout]['mean']:.3f} | "
            f"{agg['best_random_per_layout_large_budget']['layout_accuracy'][layout]['mean']:.3f} |"
        )

    lines.extend(["", "## Recommendation", ""])
    if lead_acc > rand_acc + 0.01 and lead_acc > hom_acc + 0.01 and lead_acc > shuf_acc + 0.01:
        lines.append(
            "This supports a stronger paper contribution: compact signed expression rules can share coefficients across altered morphogen layouts and still beat smooth positional controls."
        )
    elif positional_enough:
        lines.append(
            "This mostly exposes that positional smoothness is enough at this task scale. The constrained expression rule is competitive, but a larger-budget random smooth baseline matches or beats it, so the paper should not claim that expression semantics are required."
        )
    else:
        lines.append(
            "This is mixed evidence. The developmental constraints help against homogeneous and shuffled controls, but they do not create a decisive margin over the strongest smooth random baseline."
        )
    lines.extend(
        [
            "",
            "Use this as a reviewer-facing stress test either way: the result separates compact/shared developmental bias from a simpler claim that any smooth positional gate works.",
            "",
            "## Files",
            "",
            "- `results/developmental_constraints_results.json`: full payload.",
            "- `results/validation_summary.csv`: aggregate condition metrics.",
            "- `results/validation_per_seed.csv`: layout/seed/condition rows.",
            "- `results/selected_rules.csv`: expression search outputs.",
            "- `results/paired_deltas.csv`: paired accuracy deltas.",
            "",
            f"Runtime: {payload['runtime_seconds']:.2f} seconds.",
        ]
    )
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seed", type=int, default=20260524)
    p.add_argument("--search-seeds", type=int, default=4)
    p.add_argument("--validation-seeds", type=int, default=10)
    p.add_argument("--search-test-trials", type=int, default=80)
    p.add_argument("--test-trials", type=int, default=320)
    p.add_argument("--expression-random-candidates", type=int, default=24)
    p.add_argument("--generations", type=int, default=3)
    p.add_argument("--population", type=int, default=10)
    p.add_argument("--random-shared-pool", type=int, default=128)
    p.add_argument("--random-per-layout-pool", type=int, default=192)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.search_seeds = 2
        args.validation_seeds = 4
        args.search_test_trials = 48
        args.test_trials = 120
        args.expression_random_candidates = 8
        args.generations = 1
        args.population = 6
        args.random_shared_pool = 32
        args.random_per_layout_pool = 48

    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cfg = replace(
        base.Config(),
        delay_steps=32,
        train_trials=32,
        distractor_prob=0.85,
        distractor_scale=1.80,
        query_scale=0.15,
        input_noise=0.06,
        ridge_l2=0.20,
        search_seeds=tuple(range(args.search_seeds)),
        validation_seeds=tuple(range(args.validation_seeds)),
        search_test_trials=args.search_test_trials,
        test_trials=args.test_trials,
    )

    search_devs, search_bundles = make_layout_bundles(LAYOUTS, cfg.search_seeds, cfg, cfg.search_test_trials)
    validation_devs, validation_bundles = make_layout_bundles(LAYOUTS, cfg.validation_seeds, cfg, cfg.test_trials)

    families = ("signed_2param", "signed_3param", "signed_4param", "shared_morphogen5")
    searches = [
        search_expression_family(
            family,
            search_devs,
            search_bundles,
            cfg,
            args.seed + 101 * i,
            args.expression_random_candidates,
            args.generations,
            args.population,
        )
        for i, family in enumerate(families)
    ]
    selected = max(searches, key=lambda row: (row["search_metrics"]["readout_accuracy"], row["search_metrics"]["prequery_class_separation"]))
    expression_gates = gates_for_expression(
        validation_devs,
        selected["family"],
        np.asarray(selected["raw_weights"], dtype=np.float64),
    )

    rng = np.random.default_rng(args.seed + 80_000)
    shuffled_gates = {}
    for layout, gates in expression_gates.items():
        shuffled = gates.copy()
        rng.shuffle(shuffled)
        shuffled_gates[layout] = shuffled
    homogeneous = {
        layout: np.full_like(gates, float(np.mean(gates)))
        for layout, gates in expression_gates.items()
    }
    no_plasticity = {layout: np.zeros_like(gates) for layout, gates in expression_gates.items()}

    shared_random = select_random_baseline(
        "best_random_shared_position",
        expression_gates,
        search_bundles,
        cfg,
        args.seed + 90_000,
        args.random_shared_pool,
        shared_position=True,
    )
    per_layout_random = select_random_baseline(
        "best_random_per_layout_large_budget",
        expression_gates,
        search_bundles,
        cfg,
        args.seed + 100_000,
        args.random_per_layout_pool,
        shared_position=False,
    )

    conditions = {
        "shared_expression_constraints": expression_gates,
        "homogeneous_mean": homogeneous,
        "shuffled_expression": shuffled_gates,
        "best_random_shared_position": shared_random["gates"],
        "best_random_per_layout_large_budget": per_layout_random["gates"],
        "no_plasticity": no_plasticity,
    }
    aggregate, per_seed = evaluate_conditions(conditions, validation_devs, validation_bundles, cfg)
    paired = paired_deltas(per_seed, "shared_expression_constraints", list(conditions))

    payload = {
        "args": vars(args),
        "config": asdict(cfg),
        "layouts": list(LAYOUTS),
        "dev_layouts": list(validation_devs),
        "expression_searches": searches,
        "selected_expression_rule": selected,
        "selected_gate_summary_by_layout": {
            layout: gate_summary(gates, validation_devs[layout])
            for layout, gates in expression_gates.items()
        },
        "random_baselines": {
            "best_random_shared_position": {
                k: v for k, v in shared_random.items() if k != "gates"
            },
            "best_random_per_layout_large_budget": {
                k: v for k, v in per_layout_random.items() if k != "gates"
            },
        },
        "validation_aggregate": aggregate,
        "validation_per_seed": per_seed,
        "paired_accuracy_deltas": paired,
        "runtime_seconds": time.perf_counter() - t0,
    }
    (RESULTS / "developmental_constraints_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csvs(payload)
    write_report(payload)
    print(f"Done in {payload['runtime_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
