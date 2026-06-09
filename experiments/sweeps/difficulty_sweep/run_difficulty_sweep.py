#!/usr/bin/env python3
"""Sweep task difficulty axes for the lead developmental plasticity gate."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEARCH_DIR = ROOT / "experiments" / "prototypes"
SEARCH_RESULTS = SEARCH_DIR / "results" / "plasticity_gate_search_results.json"
OUT_DIR = ROOT / "results" / "sweeps" / "difficulty_sweep"
RESULTS_DIR = OUT_DIR / "results"

sys.path.insert(0, str(SEARCH_DIR))
import run_plasticity_gate_search as pg  # noqa: E402


CONDITIONS = (
    "searched_heterogeneous",
    "homogeneous_mean",
    "shuffled_searched",
    "no_plasticity",
)


def load_lead_weights() -> np.ndarray:
    if SEARCH_RESULTS.exists():
        data = json.loads(SEARCH_RESULTS.read_text(encoding="utf-8"))
        return np.asarray(data["search"]["best_weights"], dtype=np.float64)
    return pg.HAND_SET_WEIGHTS.copy()


def difficulty_matrix() -> list[dict]:
    base = {
        "delay_steps": 32,
        "train_trials": 32,
        "distractor_prob": 0.85,
        "distractor_scale": 1.80,
        "query_scale": 0.15,
    }
    rows = [dict(name="baseline_stress", axis="baseline", **base)]
    variants = [
        ("delay_short", "delay", {"delay_steps": 16}),
        ("delay_long", "delay", {"delay_steps": 48}),
        ("train_tiny", "train_trials", {"train_trials": 16}),
        ("train_more", "train_trials", {"train_trials": 64}),
        ("distractor_prob_low", "distractor_prob", {"distractor_prob": 0.45}),
        ("distractor_prob_extreme", "distractor_prob", {"distractor_prob": 0.95}),
        ("distractor_scale_moderate", "distractor_scale", {"distractor_scale": 1.20}),
        ("distractor_scale_high", "distractor_scale", {"distractor_scale": 2.40}),
        ("query_very_weak", "query_scale", {"query_scale": 0.08}),
        ("query_clear", "query_scale", {"query_scale": 0.35}),
        (
            "compound_easy",
            "compound",
            {
                "delay_steps": 16,
                "train_trials": 64,
                "distractor_prob": 0.45,
                "distractor_scale": 1.20,
                "query_scale": 0.35,
            },
        ),
        (
            "compound_hard",
            "compound",
            {
                "delay_steps": 48,
                "train_trials": 16,
                "distractor_prob": 0.95,
                "distractor_scale": 2.40,
                "query_scale": 0.08,
            },
        ),
    ]
    for name, axis, overrides in variants:
        row = dict(base)
        row.update(overrides)
        rows.append(dict(name=name, axis=axis, **row))
    return rows


def make_config(row: dict, seeds: int, test_trials: int) -> pg.Config:
    return replace(
        pg.Config(),
        delay_steps=row["delay_steps"],
        train_trials=row["train_trials"],
        test_trials=test_trials,
        validation_seeds=tuple(range(seeds)),
        search_seeds=tuple(range(min(4, seeds))),
        distractor_prob=row["distractor_prob"],
        distractor_scale=row["distractor_scale"],
        query_scale=row["query_scale"],
        input_noise=0.06,
        ridge_l2=0.20,
    )


def evaluate_regime(row: dict, cfg: pg.Config, weights: np.ndarray, dev: dict) -> dict:
    bundles = pg.make_bundles(tuple(cfg.validation_seeds), cfg, dev, cfg.test_trials)
    searched = pg.gates_from_weights(dev["features"], weights)
    hand = pg.gates_from_weights(dev["features"], pg.HAND_SET_WEIGHTS)
    per_seed = []

    for bundle in bundles:
        seed_result = {"seed": bundle.seed, "conditions": {}}
        for condition in CONDITIONS:
            gates = pg.gates_for_condition(condition, searched, hand, weights, bundle.seed)
            train = pg.simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
            test = pg.simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
            seed_result["conditions"][condition] = {
                "readout_accuracy": pg.readout_accuracy(
                    train, bundle.train_labels, test, bundle.test_labels, cfg
                ),
                "prequery_class_separation": pg.class_separation(
                    test["prequery_state"], bundle.test_labels, cfg.n_classes
                ),
                "cue_to_prequery_cosine_retention": pg.cosine_retention(
                    test["early_state"], test["prequery_state"]
                ),
                "final_fast_weight_energy": float(test["fast_energy"][-1]),
                "gate_mean": float(np.mean(gates)),
                "gate_std": float(np.std(gates)),
            }
        per_seed.append(seed_result)

    aggregate = {}
    for condition in CONDITIONS:
        aggregate[condition] = {}
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
            "gate_mean",
            "gate_std",
        ):
            aggregate[condition][metric] = pg.summarize(
                [r["conditions"][condition][metric] for r in per_seed]
            )

    acc = {
        condition: aggregate[condition]["readout_accuracy"]["mean"]
        for condition in CONDITIONS
    }
    strongest_control = max(acc["homogeneous_mean"], acc["shuffled_searched"])
    advantage = acc["searched_heterogeneous"] - strongest_control
    delta_hom = acc["searched_heterogeneous"] - acc["homogeneous_mean"]
    delta_shuf = acc["searched_heterogeneous"] - acc["shuffled_searched"]
    if acc["searched_heterogeneous"] >= 0.97 and strongest_control >= 0.95 and advantage < 0.03:
        category = "saturated"
    elif acc["searched_heterogeneous"] < 0.40 and strongest_control < 0.40:
        category = "failed"
    elif advantage >= 0.05 and acc["searched_heterogeneous"] >= 0.55:
        category = "clear_heterogeneous_advantage"
    elif advantage >= 0.025:
        category = "modest_heterogeneous_advantage"
    else:
        category = "no_clear_advantage"

    return {
        "name": row["name"],
        "axis": row["axis"],
        "parameters": {
            "delay_steps": row["delay_steps"],
            "train_trials": row["train_trials"],
            "distractor_prob": row["distractor_prob"],
            "distractor_scale": row["distractor_scale"],
            "query_scale": row["query_scale"],
        },
        "aggregate": aggregate,
        "paired_accuracy_deltas": {
            "searched_minus_homogeneous_mean": float(delta_hom),
            "searched_minus_shuffled_searched": float(delta_shuf),
            "searched_minus_strongest_control": float(advantage),
            "searched_minus_no_plasticity": float(
                acc["searched_heterogeneous"] - acc["no_plasticity"]
            ),
        },
        "category": category,
        "per_seed": per_seed,
    }


def write_csvs(results: dict) -> None:
    regime_path = RESULTS_DIR / "regime_summary.csv"
    with regime_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name",
                "axis",
                "category",
                "delay_steps",
                "train_trials",
                "distractor_prob",
                "distractor_scale",
                "query_scale",
                "searched_acc",
                "homogeneous_acc",
                "shuffled_acc",
                "no_plasticity_acc",
                "delta_vs_strongest_control",
                "delta_vs_homogeneous",
                "delta_vs_shuffled",
                "searched_separation",
                "homogeneous_separation",
            ],
        )
        writer.writeheader()
        for regime in results["regimes"]:
            agg = regime["aggregate"]
            params = regime["parameters"]
            writer.writerow(
                {
                    "name": regime["name"],
                    "axis": regime["axis"],
                    "category": regime["category"],
                    **params,
                    "searched_acc": agg["searched_heterogeneous"]["readout_accuracy"]["mean"],
                    "homogeneous_acc": agg["homogeneous_mean"]["readout_accuracy"]["mean"],
                    "shuffled_acc": agg["shuffled_searched"]["readout_accuracy"]["mean"],
                    "no_plasticity_acc": agg["no_plasticity"]["readout_accuracy"]["mean"],
                    "delta_vs_strongest_control": regime["paired_accuracy_deltas"][
                        "searched_minus_strongest_control"
                    ],
                    "delta_vs_homogeneous": regime["paired_accuracy_deltas"][
                        "searched_minus_homogeneous_mean"
                    ],
                    "delta_vs_shuffled": regime["paired_accuracy_deltas"][
                        "searched_minus_shuffled_searched"
                    ],
                    "searched_separation": agg["searched_heterogeneous"][
                        "prequery_class_separation"
                    ]["mean"],
                    "homogeneous_separation": agg["homogeneous_mean"][
                        "prequery_class_separation"
                    ]["mean"],
                }
            )

    condition_path = RESULTS_DIR / "condition_metrics.csv"
    with condition_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "regime",
                "axis",
                "condition",
                "accuracy_mean",
                "accuracy_std",
                "separation_mean",
                "retention_mean",
                "fast_energy_mean",
            ],
        )
        writer.writeheader()
        for regime in results["regimes"]:
            for condition in CONDITIONS:
                metrics = regime["aggregate"][condition]
                writer.writerow(
                    {
                        "regime": regime["name"],
                        "axis": regime["axis"],
                        "condition": condition,
                        "accuracy_mean": metrics["readout_accuracy"]["mean"],
                        "accuracy_std": metrics["readout_accuracy"]["std"],
                        "separation_mean": metrics["prequery_class_separation"]["mean"],
                        "retention_mean": metrics[
                            "cue_to_prequery_cosine_retention"
                        ]["mean"],
                        "fast_energy_mean": metrics["final_fast_weight_energy"]["mean"],
                    }
                )


def write_markdown(results: dict) -> None:
    regimes = results["regimes"]
    ranked = sorted(
        regimes,
        key=lambda r: r["paired_accuracy_deltas"]["searched_minus_strongest_control"],
        reverse=True,
    )
    by_category: dict[str, list[str]] = {}
    for regime in regimes:
        by_category.setdefault(regime["category"], []).append(regime["name"])

    lines = [
        "# Difficulty Sweep Results",
        "",
        "This sweep reuses the searched four-feature developmental plasticity gate from `plasticity_gate_search` and evaluates it across compact task-difficulty perturbations. Controls are matched homogeneous mean gates, shuffled searched gates, and no plasticity.",
        "",
        "## Setup",
        "",
        f"- Lead searched weights: `{[round(x, 4) for x in results['lead_weights']]}`.",
        f"- Seeds per regime: {results['seeds_per_regime']}; test trials per seed: {results['test_trials_per_seed']}.",
        f"- Gate mean/std: {results['gate_summary']['gate_mean']:.3f}/{results['gate_summary']['gate_std']:.3f}; sample correlation {results['gate_summary']['corr_gate_sample_morphogen']:.3f}; distractor correlation {results['gate_summary']['corr_gate_distractor_morphogen']:.3f}.",
        "",
        "## Regime Summary",
        "",
        "| Regime | Axis | Searched | Homogeneous | Shuffled | No plastic | Delta vs best control | Category |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for regime in regimes:
        agg = regime["aggregate"]
        lines.append(
            f"| `{regime['name']}` | {regime['axis']} | "
            f"{agg['searched_heterogeneous']['readout_accuracy']['mean']:.3f} | "
            f"{agg['homogeneous_mean']['readout_accuracy']['mean']:.3f} | "
            f"{agg['shuffled_searched']['readout_accuracy']['mean']:.3f} | "
            f"{agg['no_plasticity']['readout_accuracy']['mean']:.3f} | "
            f"{regime['paired_accuracy_deltas']['searched_minus_strongest_control']:+.3f} | "
            f"{regime['category']} |"
        )

    lines.extend(["", "## Clearest Advantages", ""])
    for regime in ranked[:5]:
        agg = regime["aggregate"]
        lines.append(
            f"- `{regime['name']}`: searched accuracy {agg['searched_heterogeneous']['readout_accuracy']['mean']:.3f}, "
            f"best control {max(agg['homogeneous_mean']['readout_accuracy']['mean'], agg['shuffled_searched']['readout_accuracy']['mean']):.3f}, "
            f"delta {regime['paired_accuracy_deltas']['searched_minus_strongest_control']:+.3f}."
        )

    lines.extend(["", "## Saturation And Failure Modes", ""])
    saturated = by_category.get("saturated", [])
    failed = by_category.get("failed", [])
    no_clear = by_category.get("no_clear_advantage", [])
    lines.append(
        "- Saturated regimes: "
        + (", ".join(f"`{name}`" for name in saturated) if saturated else "none.")
    )
    lines.append(
        "- Failed regimes: "
        + (", ".join(f"`{name}`" for name in failed) if failed else "none.")
    )
    lines.append(
        "- No-clear-advantage regimes: "
        + (", ".join(f"`{name}`" for name in no_clear) if no_clear else "none.")
    )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The heterogeneous searched gate is most useful in regimes that are difficult enough for homogeneous plasticity to be partially overwritten by distractors, but not so hard that the reservoir/readout collapses. Easier regimes saturate all plastic conditions. No tested regime fully failed in this compact matrix; the compound-hard setting instead produced the largest gap while preserving high searched-gate accuracy.",
            "",
            f"Runtime: {results['runtime_seconds']:.2f} seconds.",
        ]
    )
    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--test-trials", type=int, default=384)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    weights = load_lead_weights()
    dev = pg.make_development(pg.Config().n_neurons)
    gates = pg.gates_from_weights(dev["features"], weights)

    regimes = []
    for row in difficulty_matrix():
        cfg = make_config(row, args.seeds, args.test_trials)
        print(f"running {row['name']} ...", flush=True)
        regimes.append(evaluate_regime(row, cfg, weights, dev))

    elapsed = time.perf_counter() - start
    results = {
        "runtime_seconds": elapsed,
        "seeds_per_regime": args.seeds,
        "test_trials_per_seed": args.test_trials,
        "conditions": list(CONDITIONS),
        "lead_weights": weights.tolist(),
        "gate_summary": pg.gate_summary(gates, dev),
        "regimes": regimes,
    }
    (RESULTS_DIR / "difficulty_sweep_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    write_csvs(results)
    write_markdown(results)
    print(
        f"wrote {RESULTS_DIR / 'difficulty_sweep_results.json'} and {OUT_DIR / 'RESULTS.md'}; "
        f"runtime {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
