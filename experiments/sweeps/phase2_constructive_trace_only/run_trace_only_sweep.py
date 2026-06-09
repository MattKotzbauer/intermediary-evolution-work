#!/usr/bin/env python3
"""Constructive trace-only sweep for the expression-gated plasticity paper.

This phase asks whether the paper can simplify the mechanism: keep the
expression-gated per-neuron fast trace, remove the Hebbian fast matrix, and
test whether that trace-only model survives the same hard regimes and controls.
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
SEARCH_RESULTS = SRC / "results" / "plasticity_gate_search_results.json"
OUT = ROOT / "results" / "sweeps" / "phase2_constructive_trace_only"
RESULTS = OUT / "results"

sys.path.insert(0, str(SRC))
import run_plasticity_gate_search as base  # noqa: E402


PAPER_WEIGHTS = np.asarray(
    [-0.060368310468204275, 5.279707429822912, -2.593848456896162, -1.3780430903862113],
    dtype=np.float64,
)

BASELINE = {
    "delay_steps": 32,
    "train_trials": 32,
    "distractor_prob": 0.85,
    "distractor_scale": 1.80,
    "query_scale": 0.15,
}

REGIMES = [
    dict(name="baseline_stress", axis="baseline", **BASELINE),
    dict(
        name="compound_hard",
        axis="compound",
        delay_steps=48,
        train_trials=16,
        distractor_prob=0.95,
        distractor_scale=2.40,
        query_scale=0.08,
    ),
    dict(name="train_tiny", axis="train_trials", **{**BASELINE, "train_trials": 16}),
    dict(
        name="distractor_extreme",
        axis="distractor_prob",
        **{**BASELINE, "distractor_prob": 0.95, "distractor_scale": 2.40},
    ),
]


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def bootstrap_ci(deltas: list[float], seed: int = 20260524, n_boot: int = 5000) -> tuple[float, float]:
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def load_full_model_weights() -> np.ndarray:
    if SEARCH_RESULTS.exists():
        data = json.loads(SEARCH_RESULTS.read_text(encoding="utf-8"))
        return np.asarray(data["search"]["best_weights"], dtype=np.float64)
    return PAPER_WEIGHTS.copy()


def regime_config(
    row: dict,
    *,
    search_seeds: int,
    validation_seeds: int,
    search_test_trials: int,
    test_trials: int,
    random_candidates: int,
    generations: int,
    population: int,
) -> base.Config:
    return replace(
        base.Config(),
        delay_steps=row["delay_steps"],
        train_trials=row["train_trials"],
        distractor_prob=row["distractor_prob"],
        distractor_scale=row["distractor_scale"],
        query_scale=row["query_scale"],
        input_noise=0.06,
        ridge_l2=0.20,
        search_seeds=tuple(range(search_seeds)),
        validation_seeds=tuple(range(validation_seeds)),
        search_test_trials=search_test_trials,
        test_trials=test_trials,
        search_random_candidates=random_candidates,
        search_generations=generations,
        search_population=population,
    )


def feature_matrix(dev: dict[str, np.ndarray], family: str) -> tuple[np.ndarray, list[str]]:
    x = dev["position"]
    sample = dev["sample_morphogen"]
    distractor = dev["distractor_morphogen"]
    sinusoidal = dev["sinusoidal_expression"]
    grad_s = np.gradient(sample, x)
    grad_d = np.gradient(distractor, x)
    grad_s /= np.max(np.abs(grad_s)) + 1e-9
    grad_d /= np.max(np.abs(grad_d)) + 1e-9

    if family == "original4":
        return dev["features"], list(base.FEATURE_NAMES)
    if family == "sample_only":
        return np.column_stack([np.ones_like(x), sample]), ["bias", "sample_morphogen"]
    if family == "sample_distractor":
        return np.column_stack([np.ones_like(x), sample, distractor]), [
            "bias",
            "sample_morphogen",
            "distractor_morphogen",
        ]
    if family == "expanded8":
        names = [
            "bias",
            "sample_morphogen",
            "distractor_morphogen",
            "sinusoidal_expression",
            "position",
            "position_sq",
            "sample_times_distractor",
            "grad_sample_minus_grad_distractor",
        ]
        feats = np.column_stack(
            [np.ones_like(x), sample, distractor, sinusoidal, x, x * x, sample * distractor, grad_s - grad_d]
        )
        return feats, names
    raise ValueError(f"unknown family {family!r}")


def gates_from_weights(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return base.sigmoid(features @ np.asarray(weights, dtype=np.float64))


def gate_summary(gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float]:
    return base.gate_summary(gates, dev) | {
        "active_fraction_gt_0p5": float(np.mean(gates > 0.5)),
        "l1": float(np.sum(np.abs(gates))),
    }


def simulate_trace_only(
    inputs: np.ndarray,
    reservoir: dict[str, np.ndarray],
    gates: np.ndarray,
    cfg: base.Config,
) -> dict[str, np.ndarray]:
    batch, t_steps, _ = inputs.shape
    n = cfg.n_neurons
    h = np.zeros((batch, n), dtype=np.float64)
    trace = np.zeros((batch, n), dtype=np.float64)
    states = np.zeros((batch, t_steps, n), dtype=np.float64)

    w_rec = reservoir["w_rec"]
    w_in = reservoir["w_in"]
    bias = reservoir["bias"]

    for t in range(t_steps):
        recurrent = h @ w_rec.T
        drive = inputs[:, t, :] @ w_in.T
        h_new = np.tanh(recurrent + cfg.trace_gain * trace + drive + bias)
        h = (1.0 - cfg.leak) * h + cfg.leak * h_new
        states[:, t, :] = h
        trace = cfg.fast_decay * trace + cfg.trace_lr * h * gates

    return {
        "readout_state": states[:, -1, :],
        "prequery_state": states[:, -2, :],
        "early_state": states[:, 1, :],
        "fast_energy": np.zeros(t_steps, dtype=np.float64),
    }


def evaluate_rollout(
    simulator,
    gates: np.ndarray,
    bundles: list[base.TaskBundle],
    cfg: base.Config,
) -> tuple[dict[str, dict[str, float]], list[dict]]:
    per_seed = []
    for bundle in bundles:
        train = simulator(bundle.train_inputs, bundle.reservoir, gates, cfg)
        test = simulator(bundle.test_inputs, bundle.reservoir, gates, cfg)
        per_seed.append(
            {
                "seed": bundle.seed,
                "readout_accuracy": base.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg),
                "prequery_class_separation": base.class_separation(
                    test["prequery_state"], bundle.test_labels, cfg.n_classes
                ),
                "cue_to_prequery_cosine_retention": base.cosine_retention(
                    test["early_state"], test["prequery_state"]
                ),
                "final_fast_weight_energy": float(test["fast_energy"][-1]),
            }
        )

    aggregate = {}
    for metric in (
        "readout_accuracy",
        "prequery_class_separation",
        "cue_to_prequery_cosine_retention",
        "final_fast_weight_energy",
    ):
        aggregate[metric] = summarize([row[metric] for row in per_seed])
    return aggregate, per_seed


def trace_metrics(
    gates: np.ndarray,
    bundles: list[base.TaskBundle],
    cfg: base.Config,
) -> dict[str, float]:
    aggregate, _ = evaluate_rollout(simulate_trace_only, gates, bundles, cfg)
    return {
        "accuracy": aggregate["readout_accuracy"]["mean"],
        "separation": aggregate["prequery_class_separation"]["mean"],
        "retention": aggregate["cue_to_prequery_cosine_retention"]["mean"],
    }


def trace_fitness(
    weights: np.ndarray,
    features: np.ndarray,
    bundles: list[base.TaskBundle],
    cfg: base.Config,
) -> float:
    gates = gates_from_weights(features, weights)
    m = trace_metrics(gates, bundles, cfg)
    mean_gate = float(np.mean(gates))
    std_gate = float(np.std(gates))
    boundary_penalty = max(0.0, 0.06 - mean_gate) + max(0.0, mean_gate - 0.88)
    variance_penalty = max(0.0, 0.08 - std_gate)
    weight_penalty = 0.00035 * float(np.mean(weights * weights))
    return (
        m["accuracy"]
        + 0.035 * math.tanh(m["separation"] / 2.0)
        + 0.010 * m["retention"]
        - 0.25 * boundary_penalty
        - 0.25 * variance_penalty
        - weight_penalty
    )


def search_family(
    family: str,
    dev: dict[str, np.ndarray],
    bundles: list[base.TaskBundle],
    cfg: base.Config,
    seed: int,
    random_candidates: int,
    generations: int,
    population: int,
) -> dict:
    rng = np.random.default_rng(seed)
    features, names = feature_matrix(dev, family)
    dim = features.shape[1]
    candidates = [np.zeros(dim)]
    if family == "original4":
        candidates.extend([PAPER_WEIGHTS.copy(), base.HAND_SET_WEIGHTS.copy()])
    elif family == "sample_only":
        candidates.append(np.asarray([PAPER_WEIGHTS[0], PAPER_WEIGHTS[1]], dtype=np.float64))
    elif family == "sample_distractor":
        candidates.append(np.asarray([PAPER_WEIGHTS[0], PAPER_WEIGHTS[1], PAPER_WEIGHTS[2]], dtype=np.float64))
    else:
        seeded = np.zeros(dim, dtype=np.float64)
        seeded[:4] = PAPER_WEIGHTS
        candidates.append(seeded)
    while len(candidates) < random_candidates:
        candidates.append(rng.normal(0.0, rng.choice([0.75, 1.5, 2.5]), size=dim))

    best_w = candidates[0].copy()
    best_f = -1e9
    scored = []
    evals = 0
    for cand in candidates:
        cand = np.clip(cand, -8.0, 8.0)
        f = trace_fitness(cand, features, bundles, cfg)
        evals += 1
        scored.append((f, cand.copy()))
        if f > best_f:
            best_f, best_w = f, cand.copy()
    scored.sort(key=lambda item: item[0], reverse=True)

    elite_n = max(2, population // 4)
    mean = np.mean([w for _, w in scored[:elite_n]], axis=0)
    sigma = np.full(dim, 1.2, dtype=np.float64)
    trace = [{"generation": 0, "evaluations": evals, "best_fitness": float(best_f)}]

    for gen in range(generations):
        gen_scored = []
        pop = rng.normal(mean, sigma, size=(population, dim))
        pop[0] = best_w
        for cand in pop:
            cand = np.clip(cand, -8.0, 8.0)
            f = trace_fitness(cand, features, bundles, cfg)
            evals += 1
            gen_scored.append((f, cand.copy()))
            if f > best_f:
                best_f, best_w = f, cand.copy()
        gen_scored.sort(key=lambda item: item[0], reverse=True)
        elites = np.asarray([w for _, w in gen_scored[:elite_n]])
        mean = 0.70 * np.mean(elites, axis=0) + 0.30 * best_w
        sigma = np.maximum(0.18, 0.70 * sigma + 0.30 * np.std(elites, axis=0))
        trace.append({"generation": gen + 1, "evaluations": evals, "best_fitness": float(best_f)})

    gates = gates_from_weights(features, best_w)
    metrics = trace_metrics(gates, bundles, cfg)
    return {
        "family": family,
        "feature_names": names,
        "weights": best_w.tolist(),
        "best_fitness": float(best_f),
        "search_metrics": metrics,
        "gate_summary": gate_summary(gates, dev),
        "evaluations": evals,
        "optimizer_trace": trace,
    }


def smooth_random_gate(reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=reference.shape[0])
    sigma = float(rng.uniform(2.0, 12.0))
    half = max(3, int(math.ceil(4.0 * sigma)))
    xs = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / sigma) ** 2)
    kernel /= np.sum(kernel)
    field = np.convolve(raw, kernel, mode="same")
    if field.shape[0] != reference.shape[0]:
        start = (field.shape[0] - reference.shape[0]) // 2
        field = field[start : start + reference.shape[0]]
    if rng.random() < 0.5:
        order = np.argsort(field)
        out = np.empty_like(reference)
        out[order] = np.sort(reference)
        return out
    field = (field - np.mean(field)) / (np.std(field) + 1e-9)
    return np.clip(float(np.mean(reference)) + float(np.std(reference)) * field, 0.0, 1.0)


def select_best_random_trace_gate(
    reference: np.ndarray,
    bundles: list[base.TaskBundle],
    cfg: base.Config,
    seed: int,
    pool: int,
) -> dict:
    rng = np.random.default_rng(seed)
    best = None
    top_scores = []
    for idx in range(pool):
        gates = smooth_random_gate(reference, rng)
        score = trace_metrics(gates, bundles, cfg)["accuracy"]
        top_scores.append((score, idx))
        if best is None or score > best["selection_accuracy"]:
            best = {"index": idx, "selection_accuracy": float(score), "gates": gates}
    top_scores.sort(reverse=True)
    return {
        "index": best["index"],
        "selection_accuracy": best["selection_accuracy"],
        "gates": best["gates"],
        "top_selection_scores": [
            {"rank": rank + 1, "candidate_index": idx, "accuracy": float(score)}
            for rank, (score, idx) in enumerate(top_scores[:10])
        ],
    }


def condition_table(evaluation: dict) -> list[dict]:
    rows = []
    for name, metrics in evaluation["aggregate"].items():
        acc = metrics["readout_accuracy"]
        sep = metrics["prequery_class_separation"]
        rows.append(
            {
                "regime": evaluation["regime"],
                "condition": name,
                "accuracy_mean": acc["mean"],
                "accuracy_std": acc["std"],
                "separation_mean": sep["mean"],
                "retention_mean": metrics["cue_to_prequery_cosine_retention"]["mean"],
                "fast_energy_mean": metrics["final_fast_weight_energy"]["mean"],
            }
        )
    return rows


def evaluate_regime(args: argparse.Namespace, regime: dict, dev: dict[str, np.ndarray], full_weights: np.ndarray) -> dict:
    cfg = regime_config(
        regime,
        search_seeds=args.search_seeds,
        validation_seeds=args.validation_seeds,
        search_test_trials=args.search_test_trials,
        test_trials=args.test_trials,
        random_candidates=args.search_random_candidates,
        generations=args.search_generations,
        population=args.search_population,
    )
    search_bundles = base.make_bundles(cfg.search_seeds, cfg, dev, cfg.search_test_trials)
    validation_bundles = base.make_bundles(cfg.validation_seeds, cfg, dev, cfg.test_trials)

    searches = []
    for i, family in enumerate(("original4", "sample_only", "sample_distractor", "expanded8")):
        searches.append(
            search_family(
                family,
                dev,
                search_bundles,
                cfg,
                seed=args.seed + 1000 * (REGIMES.index(regime) + 1) + i,
                random_candidates=args.search_random_candidates,
                generations=args.search_generations,
                population=args.search_population,
            )
        )
    best = max(searches, key=lambda row: (row["search_metrics"]["accuracy"], row["search_metrics"]["separation"]))
    best_features, _ = feature_matrix(dev, best["family"])
    expression_gates = gates_from_weights(best_features, np.asarray(best["weights"], dtype=np.float64))

    rng = np.random.default_rng(args.seed + 50_000 + REGIMES.index(regime))
    shuffled = expression_gates.copy()
    rng.shuffle(shuffled)
    random_pick = select_best_random_trace_gate(
        expression_gates,
        search_bundles,
        cfg,
        seed=args.seed + 70_000 + REGIMES.index(regime),
        pool=args.random_pool,
    )
    full_gates = base.gates_from_weights(dev["features"], full_weights)

    named = {
        "trace_only_expression": (simulate_trace_only, expression_gates),
        "full_model_current_gate": (base.simulate, full_gates),
        "full_model_same_trace_gate": (base.simulate, expression_gates),
        "trace_only_homogeneous_mean": (simulate_trace_only, np.full_like(expression_gates, float(np.mean(expression_gates)))),
        "trace_only_shuffled": (simulate_trace_only, shuffled),
        "trace_only_best_random": (simulate_trace_only, random_pick["gates"]),
        "no_plasticity": (simulate_trace_only, np.zeros_like(expression_gates)),
    }

    aggregate = {}
    per_seed: dict[str, dict] = {}
    for name, (simulator, gates) in named.items():
        aggregate[name], rows = evaluate_rollout(simulator, gates, validation_bundles, cfg)
        for row in rows:
            per_seed.setdefault(str(row["seed"]), {"seed": row["seed"], "conditions": {}})
            per_seed[str(row["seed"])]["conditions"][name] = row

    expr_acc = np.asarray(
        [row["conditions"]["trace_only_expression"]["readout_accuracy"] for row in per_seed.values()],
        dtype=np.float64,
    )
    paired = {}
    for condition in named:
        if condition == "trace_only_expression":
            continue
        other = np.asarray([row["conditions"][condition]["readout_accuracy"] for row in per_seed.values()], dtype=np.float64)
        deltas = expr_acc - other
        lo, hi = bootstrap_ci(deltas.tolist())
        paired[f"trace_only_expression_minus_{condition}"] = {
            "mean_delta": float(np.mean(deltas)),
            "ci95_low": lo,
            "ci95_high": hi,
            "wins": int(np.sum(deltas > 0)),
            "losses": int(np.sum(deltas < 0)),
            "n": int(deltas.size),
        }

    return {
        "regime": regime["name"],
        "axis": regime["axis"],
        "parameters": {k: regime[k] for k in BASELINE},
        "config": asdict(cfg),
        "searches": searches,
        "selected_expression_gate": best,
        "selected_gate_summary": gate_summary(expression_gates, dev),
        "full_model_gate_summary": gate_summary(full_gates, dev),
        "best_random_trace_gate": {
            "index": random_pick["index"],
            "selection_accuracy": random_pick["selection_accuracy"],
            "gate_summary": gate_summary(random_pick["gates"], dev),
            "top_selection_scores": random_pick["top_selection_scores"],
        },
        "aggregate": aggregate,
        "paired_accuracy_deltas": paired,
        "per_seed": sorted(per_seed.values(), key=lambda row: row["seed"]),
    }


def write_csvs(payload: dict) -> None:
    summary_rows = []
    for evaluation in payload["evaluations"]:
        summary_rows.extend(condition_table(evaluation))
    with (RESULTS / "condition_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with (RESULTS / "paired_deltas.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["regime", "comparison", "mean_delta", "ci95_low", "ci95_high", "wins", "losses", "n"],
        )
        writer.writeheader()
        for evaluation in payload["evaluations"]:
            for name, row in evaluation["paired_accuracy_deltas"].items():
                writer.writerow({"regime": evaluation["regime"], "comparison": name, **row})

    with (RESULTS / "selected_gates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "regime",
                "family",
                "weights",
                "search_accuracy",
                "search_separation",
                "gate_mean",
                "gate_std",
                "corr_sample",
                "corr_distractor",
                "active_fraction_gt_0p5",
            ],
        )
        writer.writeheader()
        for evaluation in payload["evaluations"]:
            gate = evaluation["selected_gate_summary"]
            selected = evaluation["selected_expression_gate"]
            writer.writerow(
                {
                    "regime": evaluation["regime"],
                    "family": selected["family"],
                    "weights": json.dumps([round(float(x), 6) for x in selected["weights"]]),
                    "search_accuracy": selected["search_metrics"]["accuracy"],
                    "search_separation": selected["search_metrics"]["separation"],
                    "gate_mean": gate["gate_mean"],
                    "gate_std": gate["gate_std"],
                    "corr_sample": gate["corr_gate_sample_morphogen"],
                    "corr_distractor": gate["corr_gate_distractor_morphogen"],
                    "active_fraction_gt_0p5": gate["active_fraction_gt_0p5"],
                }
            )


def write_markdown(payload: dict) -> None:
    lines = [
        "# Phase 2 Constructive Trace-Only Sweep",
        "",
        "Question: can the paper pivot from full plasticity to expression-gated fast trace memory by removing the Hebbian fast matrix?",
        "",
        "## Setup",
        "",
        f"- Regimes: {', '.join('`' + row['name'] + '`' for row in REGIMES)}.",
        f"- Search seeds per regime: {payload['args']['search_seeds']}; validation seeds: {payload['args']['validation_seeds']}; test trials/seed: {payload['args']['test_trials']}.",
        f"- Search budget per expression family: {payload['args']['search_random_candidates']} random candidates plus {payload['args']['search_generations']} ES generations x {payload['args']['search_population']} population.",
        "- Controls: current full model, full model with the same selected trace gate, homogeneous trace gate, shuffled trace gate, best-of-random smooth trace gate, and no plasticity.",
        "",
        "## Main Results",
        "",
        "| Regime | Selected family | Trace-only acc | Full current acc | Full same-gate acc | Hom acc | Shuf acc | Best-rand acc | No plasticity | Delta vs strongest trace control |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    trace_beats_full = []
    trace_beats_controls = []
    for evaluation in payload["evaluations"]:
        agg = evaluation["aggregate"]
        trace = agg["trace_only_expression"]["readout_accuracy"]["mean"]
        full_current = agg["full_model_current_gate"]["readout_accuracy"]["mean"]
        full_same = agg["full_model_same_trace_gate"]["readout_accuracy"]["mean"]
        hom = agg["trace_only_homogeneous_mean"]["readout_accuracy"]["mean"]
        shuf = agg["trace_only_shuffled"]["readout_accuracy"]["mean"]
        rand = agg["trace_only_best_random"]["readout_accuracy"]["mean"]
        none = agg["no_plasticity"]["readout_accuracy"]["mean"]
        strongest_trace_control = max(hom, shuf, rand)
        trace_beats_full.append(trace - full_current)
        trace_beats_controls.append(trace - strongest_trace_control)
        lines.append(
            f"| `{evaluation['regime']}` | `{evaluation['selected_expression_gate']['family']}` | "
            f"{trace:.3f} | {full_current:.3f} | {full_same:.3f} | {hom:.3f} | {shuf:.3f} | "
            f"{rand:.3f} | {none:.3f} | {trace - strongest_trace_control:+.3f} |"
        )

    lines.extend(["", "## Paired Accuracy Deltas", ""])
    lines.append("| Regime | vs full current | vs hom | vs shuf | vs best random | vs no plasticity |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for evaluation in payload["evaluations"]:
        paired = evaluation["paired_accuracy_deltas"]
        def md(cond: str) -> float:
            return paired[f"trace_only_expression_minus_{cond}"]["mean_delta"]
        lines.append(
            f"| `{evaluation['regime']}` | {md('full_model_current_gate'):+.3f} | "
            f"{md('trace_only_homogeneous_mean'):+.3f} | {md('trace_only_shuffled'):+.3f} | "
            f"{md('trace_only_best_random'):+.3f} | {md('no_plasticity'):+.3f} |"
        )

    mean_vs_full = float(np.mean(trace_beats_full))
    mean_vs_controls = float(np.mean(trace_beats_controls))
    positive_controls = int(np.sum(np.asarray(trace_beats_controls) > 0.0))
    positive_full = int(np.sum(np.asarray(trace_beats_full) > 0.0))

    lines.extend(
        [
            "",
            "## Selected Gates",
            "",
            "| Regime | Weights | Gate mean/std | Corr sample | Corr distractor |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for evaluation in payload["evaluations"]:
        gate = evaluation["selected_gate_summary"]
        weights = [round(float(x), 3) for x in evaluation["selected_expression_gate"]["weights"]]
        lines.append(
            f"| `{evaluation['regime']}` | `{weights}` | {gate['gate_mean']:.3f}/{gate['gate_std']:.3f} | "
            f"{gate['corr_gate_sample_morphogen']:+.3f} | {gate['corr_gate_distractor_morphogen']:+.3f} |"
        )

    lines.extend(["", "## Recommendation", ""])
    if positive_controls == len(REGIMES) and mean_vs_controls >= 0.01 and mean_vs_full >= -0.01:
        lines.append(
            "Pivot candidate: the trace-only expression gate beats the strongest trace-only control in every tested regime and is roughly competitive with the current full model. The paper can simplify toward expression-gated fast trace memory, with the Hebbian matrix demoted to an ablation or removed."
        )
    elif positive_controls >= len(REGIMES) - 1 and mean_vs_full >= -0.02:
        lines.append(
            "Qualified pivot: trace-only is close enough to the full model to be a credible main-mechanism rewrite, but at least one regime/control weakens the claim. Present the Hebbian matrix as unnecessary for most stress tests only after a larger replication."
        )
    else:
        lines.append(
            "Do not pivot yet. Trace-only removes mechanism complexity, but it does not consistently beat the trace controls and/or lags the current full model enough that the main paper should keep full plasticity unless a larger sweep reverses this."
        )
    lines.append(
        f"Across regimes, trace-only minus current full model averaged {mean_vs_full:+.3f} accuracy ({positive_full}/{len(REGIMES)} positive), and trace-only minus the strongest trace control averaged {mean_vs_controls:+.3f} ({positive_controls}/{len(REGIMES)} positive)."
    )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `results/trace_only_sweep_results.json`: full search traces, aggregates, and per-seed rows.",
            "- `results/condition_summary.csv`: one row per regime-condition aggregate.",
            "- `results/paired_deltas.csv`: paired accuracy deltas for the selected trace-only model.",
            "- `results/selected_gates.csv`: selected expression family, weights, and gate morphology.",
            "",
            f"Runtime: {payload['runtime_seconds']:.2f} seconds.",
        ]
    )
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260524)
    parser.add_argument("--search-seeds", type=int, default=4)
    parser.add_argument("--validation-seeds", type=int, default=8)
    parser.add_argument("--search-test-trials", type=int, default=96)
    parser.add_argument("--test-trials", type=int, default=320)
    parser.add_argument("--search-random-candidates", type=int, default=20)
    parser.add_argument("--search-generations", type=int, default=3)
    parser.add_argument("--search-population", type=int, default=10)
    parser.add_argument("--random-pool", type=int, default=80)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.search_seeds = 2
        args.validation_seeds = 3
        args.search_test_trials = 48
        args.test_trials = 120
        args.search_random_candidates = 8
        args.search_generations = 1
        args.search_population = 6
        args.random_pool = 16

    RESULTS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    dev = base.make_development(base.Config().n_neurons)
    full_weights = load_full_model_weights()

    evaluations = []
    for regime in REGIMES:
        print(f"searching and evaluating trace-only gate for {regime['name']} ...", flush=True)
        evaluations.append(evaluate_regime(args, regime, dev, full_weights))

    payload = {
        "args": vars(args),
        "regimes": REGIMES,
        "full_model_weights": full_weights.tolist(),
        "evaluations": evaluations,
        "runtime_seconds": time.perf_counter() - start,
    }
    (RESULTS / "trace_only_sweep_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_csvs(payload)
    write_markdown(payload)
    print(f"wrote {RESULTS / 'trace_only_sweep_results.json'} and {OUT / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
