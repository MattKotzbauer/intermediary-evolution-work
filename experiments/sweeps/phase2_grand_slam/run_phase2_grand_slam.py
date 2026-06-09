#!/usr/bin/env python3
"""Longer phase-2 experiment suite for the expression-gated plasticity paper.

The goal is not to make every result look good. It is to generate a larger
pool of evidence and harder controls, then let the paper use only what
survives.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "experiments" / "prototypes"
sys.path.insert(0, str(SRC))

import run_plasticity_gate_search as base  # noqa: E402


OUT = Path(__file__).resolve().parent
RESULTS = OUT / "results"

SEARCHED_WEIGHTS = np.asarray([-0.0604, 5.2797, -2.5938, -1.3780], dtype=np.float64)


def summarize(xs: list[float]) -> dict[str, float]:
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def bootstrap_ci(deltas: np.ndarray, seed: int = 0, n_boot: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, deltas.size, size=(n_boot, deltas.size))
    means = deltas[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def paired(a: list[float], b: list[float]) -> dict[str, float]:
    deltas = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    lo, hi = bootstrap_ci(deltas)
    sd = float(np.std(deltas, ddof=1)) if deltas.size > 1 else 0.0
    return {
        "mean_delta": float(np.mean(deltas)),
        "std_delta": sd,
        "ci95_low": lo,
        "ci95_high": hi,
        "wins": int(np.sum(deltas > 0)),
        "losses": int(np.sum(deltas < 0)),
        "n": int(deltas.size),
    }


def make_cfg(args: argparse.Namespace, seeds: int | None = None) -> base.Config:
    validation_seeds = tuple(range(args.validation_seeds if seeds is None else seeds))
    return base.Config(
        validation_seeds=validation_seeds,
        search_seeds=tuple(range(args.search_seeds)),
        test_trials=args.test_trials,
        search_test_trials=args.search_test_trials,
        train_trials=args.train_trials,
        delay_steps=args.delay_steps,
        distractor_prob=args.distractor_prob,
        distractor_scale=args.distractor_scale,
        query_scale=args.query_scale,
    )


def gate_summary(gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "mean": float(np.mean(gates)),
        "std": float(np.std(gates)),
        "min": float(np.min(gates)),
        "max": float(np.max(gates)),
        "corr_sample": float(np.corrcoef(gates, dev["sample_morphogen"])[0, 1]),
        "corr_distractor": float(np.corrcoef(gates, dev["distractor_morphogen"])[0, 1]),
    }


def smooth_random_gate(n: int, rng: np.random.Generator, reference: np.ndarray | None = None) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=n)
    kernel_x = np.linspace(-2.5, 2.5, 17)
    kernel = np.exp(-(kernel_x**2))
    kernel /= np.sum(kernel)
    field = np.convolve(raw, kernel, mode="same")
    if reference is not None:
        order = np.argsort(field)
        values = np.sort(reference)
        out = np.empty_like(reference)
        out[order] = values
        return out
    field = (field - field.mean()) / (field.std() + 1e-9)
    return base.sigmoid(0.25 + 1.5 * field)


def feature_matrix(dev: dict[str, np.ndarray], family: str) -> tuple[np.ndarray, list[str]]:
    x = dev["position"]
    sample = dev["sample_morphogen"]
    distractor = dev["distractor_morphogen"]
    sinusoidal = dev["sinusoidal_expression"]
    if family == "original4":
        return dev["features"], list(base.FEATURE_NAMES)
    if family == "sample_only":
        return np.column_stack([np.ones_like(x), sample]), ["bias", "sample"]
    if family == "distractor_only":
        return np.column_stack([np.ones_like(x), distractor]), ["bias", "distractor"]
    if family == "coord_poly":
        return np.column_stack([np.ones_like(x), x, x**2, x**3]), ["bias", "x", "x2", "x3"]
    if family == "coord_fourier":
        return np.column_stack(
            [np.ones_like(x), x, np.sin(np.pi * x), np.cos(np.pi * x), np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)]
        ), ["bias", "x", "sin1", "cos1", "sin2", "cos2"]
    if family == "expanded8":
        grad_s = np.gradient(sample)
        grad_d = np.gradient(distractor)
        return np.column_stack(
            [np.ones_like(x), sample, distractor, sinusoidal, x, x**2, sample * distractor, grad_s - grad_d]
        ), ["bias", "sample", "distractor", "sinusoidal", "x", "x2", "sample*distractor", "grad_diff"]
    raise ValueError(f"unknown family {family}")


def gates_from_feature_weights(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return base.sigmoid(features @ np.asarray(weights, dtype=np.float64))


def evaluate_named_gates(
    named_gates: dict[str, np.ndarray],
    bundles: list[base.TaskBundle],
    cfg: base.Config,
) -> tuple[dict, list[dict]]:
    per_seed = []
    for bundle in bundles:
        row = {"seed": bundle.seed, "conditions": {}}
        for name, gates in named_gates.items():
            train = base.simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
            test = base.simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
            row["conditions"][name] = {
                "accuracy": base.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg),
                "separation": base.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes),
                "retention": base.cosine_retention(test["early_state"], test["prequery_state"]),
                "fast_energy": float(test["fast_energy"][-1]),
            }
        per_seed.append(row)

    aggregate = {}
    for name in named_gates:
        aggregate[name] = {}
        for metric in ["accuracy", "separation", "retention", "fast_energy"]:
            aggregate[name][metric] = summarize([r["conditions"][name][metric] for r in per_seed])
    if "searched_original4" in named_gates:
        aggregate["paired_vs_searched"] = {}
        searched = [r["conditions"]["searched_original4"]["accuracy"] for r in per_seed]
        for name in named_gates:
            if name == "searched_original4":
                continue
            other = [r["conditions"][name]["accuracy"] for r in per_seed]
            aggregate["paired_vs_searched"][name] = paired(searched, other)
    return aggregate, per_seed


def random_search_family(
    family: str,
    dev: dict[str, np.ndarray],
    search_bundles: list[base.TaskBundle],
    cfg: base.Config,
    rng: np.random.Generator,
    candidates: int,
    top_k: int,
) -> list[dict]:
    features, names = feature_matrix(dev, family)
    scored = []
    seeded = []
    if family == "original4":
        seeded.append(SEARCHED_WEIGHTS)
    if family == "sample_only":
        seeded.append(np.asarray([-0.0604, 5.2797]))
    if family == "distractor_only":
        seeded.append(np.asarray([-0.0604, -2.5938]))
    for w in seeded:
        gates = gates_from_feature_weights(features, w)
        metrics = base.evaluate_gate_on_bundles(gates, search_bundles, cfg, include_dynamics=True)
        scored.append((metrics["accuracy_mean"], w, metrics))
    for _ in range(candidates):
        scale = rng.choice([0.75, 1.5, 3.0])
        w = rng.normal(0.0, scale, size=features.shape[1])
        gates = gates_from_feature_weights(features, w)
        std = float(np.std(gates))
        if std < 0.08:
            continue
        metrics = base.evaluate_gate_on_bundles(gates, search_bundles, cfg, include_dynamics=True)
        score = metrics["accuracy_mean"] + 0.025 * math.tanh(metrics["separation_mean"] / 2.0)
        scored.append((score, w, metrics))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    for rank, (score, w, metrics) in enumerate(scored[:top_k], start=1):
        gates = gates_from_feature_weights(features, w)
        out.append(
            {
                "family": family,
                "rank": rank,
                "feature_names": names,
                "weights": w.tolist(),
                "search_score": float(score),
                "search_metrics": metrics,
                "gate_summary": gate_summary(gates, dev),
            }
        )
    return out


def run_suite(args: argparse.Namespace) -> dict:
    start = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    cfg = make_cfg(args)
    dev = base.make_development(cfg.n_neurons)
    reference = base.gates_from_weights(dev["features"], SEARCHED_WEIGHTS)

    search_cfg = replace(cfg, validation_seeds=tuple(range(args.search_seeds)))
    search_bundles = base.make_bundles(search_cfg.validation_seeds, search_cfg, dev, cfg.search_test_trials)
    validation_bundles = base.make_bundles(cfg.validation_seeds, cfg, dev, cfg.test_trials)

    family_candidates = []
    for family in ["original4", "sample_only", "distractor_only", "coord_poly", "coord_fourier", "expanded8"]:
        family_candidates.extend(
            random_search_family(
                family,
                dev,
                search_bundles,
                cfg,
                rng,
                args.family_candidates,
                args.family_top_k,
            )
        )

    named = {
        "searched_original4": reference,
        "homogeneous_mean": np.full_like(reference, float(np.mean(reference))),
        "sample_only_fixed": gates_from_feature_weights(feature_matrix(dev, "sample_only")[0], np.asarray([-0.0604, 5.2797])),
        "distractor_only_fixed": gates_from_feature_weights(feature_matrix(dev, "distractor_only")[0], np.asarray([-0.0604, -2.5938])),
        "position_shifted": np.roll(reference, reference.size // 4),
        "inverted": 1.0 - reference,
    }

    top_candidates = sorted(family_candidates, key=lambda c: c["search_score"], reverse=True)[: args.validate_top_k]
    for candidate in top_candidates:
        features, _ = feature_matrix(dev, candidate["family"])
        gates = gates_from_feature_weights(features, np.asarray(candidate["weights"]))
        named[f"{candidate['family']}_rank{candidate['rank']}"] = gates

    random_pool = []
    for i in range(args.random_pool):
        gates = smooth_random_gate(reference.size, rng, reference if args.match_random_marginal else None)
        metrics = base.evaluate_gate_on_bundles(gates, search_bundles, cfg, include_dynamics=False)
        random_pool.append((metrics["accuracy_mean"], i, gates))
    random_pool.sort(key=lambda x: x[0], reverse=True)
    for rank, (score, idx, gates) in enumerate(random_pool[: args.random_top_k], start=1):
        named[f"best_random_smooth_{rank}"] = gates

    aggregate, per_seed = evaluate_named_gates(named, validation_bundles, cfg)

    payload = {
        "config": asdict(cfg),
        "args": vars(args),
        "searched_gate": gate_summary(reference, dev),
        "family_candidates": family_candidates,
        "validated_conditions": list(named.keys()),
        "aggregate": aggregate,
        "per_seed": per_seed,
        "random_pool_top_search_scores": [
            {"rank": rank + 1, "pool_index": idx, "search_accuracy": float(score)}
            for rank, (score, idx, _gates) in enumerate(random_pool[:20])
        ],
        "runtime_seconds": time.perf_counter() - start,
    }
    return payload


def write_outputs(payload: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "phase2_grand_slam_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with (RESULTS / "condition_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "acc_mean", "acc_std", "sep_mean", "sep_std", "delta_vs_searched", "ci_low", "ci_high", "wins", "losses"])
        paired_map = payload["aggregate"].get("paired_vs_searched", {})
        for name, metrics in payload["aggregate"].items():
            if name == "paired_vs_searched":
                continue
            p = paired_map.get(name, {})
            writer.writerow(
                [
                    name,
                    metrics["accuracy"]["mean"],
                    metrics["accuracy"]["std"],
                    metrics["separation"]["mean"],
                    metrics["separation"]["std"],
                    p.get("mean_delta", ""),
                    p.get("ci95_low", ""),
                    p.get("ci95_high", ""),
                    p.get("wins", ""),
                    p.get("losses", ""),
                ]
            )

    agg = payload["aggregate"]
    lines = [
        "# Phase 2 Grand-Slam Sweep",
        "",
        "This is a longer adversarial sweep: feature-family searches, best-of-random smooth gates, matched controls, and larger paired validation.",
        "",
        f"Runtime: {payload['runtime_seconds']:.2f}s.",
        f"Validation seeds: {len(payload['config']['validation_seeds'])}; test trials/seed: {payload['config']['test_trials']}.",
        "",
        "## Main Conditions",
        "",
    ]
    paired_map = agg.get("paired_vs_searched", {})
    for name, metrics in sorted(
        [(k, v) for k, v in agg.items() if k != "paired_vs_searched"],
        key=lambda item: item[1]["accuracy"]["mean"],
        reverse=True,
    )[:25]:
        acc = metrics["accuracy"]
        sep = metrics["separation"]
        if name == "searched_original4":
            lines.append(f"- `{name}`: acc {acc['mean']:.3f} +/- {acc['std']:.3f}; sep {sep['mean']:.3f} +/- {sep['std']:.3f}.")
        else:
            p = paired_map[name]
            lines.append(
                f"- `{name}`: acc {acc['mean']:.3f} +/- {acc['std']:.3f}; "
                f"sep {sep['mean']:.3f} +/- {sep['std']:.3f}; "
                f"searched-minus delta {p['mean_delta']:+.3f} [{p['ci95_low']:+.3f}, {p['ci95_high']:+.3f}], "
                f"wins/losses {p['wins']}/{p['losses']}."
            )
    lines.extend(["", "## Best Feature-Family Search Candidates", ""])
    for cand in sorted(payload["family_candidates"], key=lambda c: c["search_score"], reverse=True)[:20]:
        gs = cand["gate_summary"]
        lines.append(
            f"- `{cand['family']}` rank {cand['rank']}: search score {cand['search_score']:.3f}; "
            f"sample corr {gs['corr_sample']:+.3f}; distractor corr {gs['corr_distractor']:+.3f}; "
            f"weights {[round(x, 3) for x in cand['weights']]}."
        )
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260524)
    parser.add_argument("--validation-seeds", type=int, default=48)
    parser.add_argument("--search-seeds", type=int, default=8)
    parser.add_argument("--train-trials", type=int, default=32)
    parser.add_argument("--test-trials", type=int, default=768)
    parser.add_argument("--search-test-trials", type=int, default=192)
    parser.add_argument("--delay-steps", type=int, default=32)
    parser.add_argument("--distractor-prob", type=float, default=0.85)
    parser.add_argument("--distractor-scale", type=float, default=1.80)
    parser.add_argument("--query-scale", type=float, default=0.15)
    parser.add_argument("--family-candidates", type=int, default=160)
    parser.add_argument("--family-top-k", type=int, default=4)
    parser.add_argument("--validate-top-k", type=int, default=16)
    parser.add_argument("--random-pool", type=int, default=240)
    parser.add_argument("--random-top-k", type=int, default=10)
    parser.add_argument("--match-random-marginal", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = run_suite(args)
    write_outputs(payload)
    print(f"wrote {RESULTS / 'phase2_grand_slam_results.json'} and {OUT / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
