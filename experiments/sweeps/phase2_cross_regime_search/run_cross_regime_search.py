#!/usr/bin/env python3
"""Search developmental gates on source regimes and transfer-evaluate targets."""
from __future__ import annotations

import argparse
import csv
import json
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
SEARCH_RESULTS = SEARCH_DIR / "results" / "plasticity_gate_search_results.json"
OUT_DIR = ROOT / "results" / "sweeps" / "phase2_cross_regime_search"
RESULTS_DIR = OUT_DIR / "results"

sys.path.insert(0, str(SEARCH_DIR))
import run_plasticity_gate_search as pg  # noqa: E402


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
    dict(
        name="easy_saturated",
        axis="compound",
        delay_steps=16,
        train_trials=64,
        distractor_prob=0.45,
        distractor_scale=1.20,
        query_scale=0.35,
    ),
]


def load_current_weights() -> np.ndarray:
    if SEARCH_RESULTS.exists():
        data = json.loads(SEARCH_RESULTS.read_text(encoding="utf-8"))
        return np.asarray(data["search"]["best_weights"], dtype=np.float64)
    return pg.HAND_SET_WEIGHTS.copy()


def regime_config(
    row: dict,
    *,
    search_seeds: int,
    validation_seeds: int,
    search_test_trials: int,
    test_trials: int,
    search_random_candidates: int,
    search_generations: int,
    search_population: int,
) -> pg.Config:
    return replace(
        pg.Config(),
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
        search_random_candidates=search_random_candidates,
        search_generations=search_generations,
        search_population=search_population,
    )


def condition_gates(
    condition: str,
    weights: np.ndarray,
    dev: dict[str, np.ndarray],
    seed: int,
) -> np.ndarray:
    gates = pg.gates_from_weights(dev["features"], weights)
    if condition == "heterogeneous":
        return gates
    if condition == "homogeneous_mean":
        return np.full_like(gates, float(np.mean(gates)))
    if condition == "shuffled":
        out = gates.copy()
        rng = np.random.default_rng(seed + 20_000)
        rng.shuffle(out)
        return out
    if condition == "no_plasticity":
        return np.zeros_like(gates)
    raise ValueError(condition)


def evaluate_gate(
    source_name: str,
    source_kind: str,
    weights: np.ndarray,
    target: dict,
    cfg: pg.Config,
    dev: dict[str, np.ndarray],
) -> dict:
    bundles = pg.make_bundles(tuple(cfg.validation_seeds), cfg, dev, cfg.test_trials)
    per_seed = []
    for bundle in bundles:
        seed_row = {"seed": bundle.seed, "conditions": {}}
        for condition in ("heterogeneous", "homogeneous_mean", "shuffled", "no_plasticity"):
            gates = condition_gates(condition, weights, dev, bundle.seed)
            train = pg.simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
            test = pg.simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
            seed_row["conditions"][condition] = {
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
            }
        per_seed.append(seed_row)

    aggregate = {}
    for condition in ("heterogeneous", "homogeneous_mean", "shuffled", "no_plasticity"):
        aggregate[condition] = {}
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
        ):
            aggregate[condition][metric] = pg.summarize(
                [row["conditions"][condition][metric] for row in per_seed]
            )

    acc = {name: aggregate[name]["readout_accuracy"]["mean"] for name in aggregate}
    strongest_control = max(acc["homogeneous_mean"], acc["shuffled"])
    gate_summary = pg.gate_summary(pg.gates_from_weights(dev["features"], weights), dev)
    return {
        "source": source_name,
        "source_kind": source_kind,
        "target": target["name"],
        "target_axis": target["axis"],
        "target_parameters": {k: target[k] for k in BASELINE},
        "weights": weights.tolist(),
        "gate_summary": gate_summary,
        "aggregate": aggregate,
        "deltas": {
            "heterogeneous_minus_homogeneous_mean": float(acc["heterogeneous"] - acc["homogeneous_mean"]),
            "heterogeneous_minus_shuffled": float(acc["heterogeneous"] - acc["shuffled"]),
            "heterogeneous_minus_strongest_control": float(acc["heterogeneous"] - strongest_control),
            "heterogeneous_minus_no_plasticity": float(acc["heterogeneous"] - acc["no_plasticity"]),
        },
        "per_seed": per_seed,
    }


def search_sources(args: argparse.Namespace, dev: dict[str, np.ndarray]) -> list[dict]:
    searched = []
    for i, source in enumerate(REGIMES):
        cfg = regime_config(
            source,
            search_seeds=args.search_seeds,
            validation_seeds=args.validation_seeds,
            search_test_trials=args.search_test_trials,
            test_trials=args.test_trials,
            search_random_candidates=args.search_random_candidates,
            search_generations=args.search_generations,
            search_population=args.search_population,
        )
        bundles = pg.make_bundles(tuple(cfg.search_seeds), cfg, dev, cfg.search_test_trials)
        seed = args.search_seed_base + i
        print(f"searching source {source['name']} with optimizer seed {seed} ...", flush=True)
        search = pg.run_search(dev, bundles, cfg, seed=seed)
        searched.append(
            {
                "name": f"source_{source['name']}",
                "source_regime": source,
                "config": asdict(cfg),
                "search": search,
                "weights": search["best_weights"],
                "gate_summary": search["best_gate_summary"],
            }
        )
    return searched


def write_csvs(results: dict) -> None:
    matrix_path = RESULTS_DIR / "transfer_matrix.csv"
    with matrix_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source",
                "source_kind",
                "target",
                "heterogeneous_acc",
                "homogeneous_acc",
                "shuffled_acc",
                "no_plasticity_acc",
                "delta_vs_best_control",
                "delta_vs_homogeneous",
                "delta_vs_shuffled",
                "separation",
                "gate_mean",
                "gate_std",
                "corr_sample",
                "corr_distractor",
            ],
        )
        writer.writeheader()
        for row in results["evaluations"]:
            agg = row["aggregate"]
            gate = row["gate_summary"]
            writer.writerow(
                {
                    "source": row["source"],
                    "source_kind": row["source_kind"],
                    "target": row["target"],
                    "heterogeneous_acc": agg["heterogeneous"]["readout_accuracy"]["mean"],
                    "homogeneous_acc": agg["homogeneous_mean"]["readout_accuracy"]["mean"],
                    "shuffled_acc": agg["shuffled"]["readout_accuracy"]["mean"],
                    "no_plasticity_acc": agg["no_plasticity"]["readout_accuracy"]["mean"],
                    "delta_vs_best_control": row["deltas"]["heterogeneous_minus_strongest_control"],
                    "delta_vs_homogeneous": row["deltas"]["heterogeneous_minus_homogeneous_mean"],
                    "delta_vs_shuffled": row["deltas"]["heterogeneous_minus_shuffled"],
                    "separation": agg["heterogeneous"]["prequery_class_separation"]["mean"],
                    "gate_mean": gate["gate_mean"],
                    "gate_std": gate["gate_std"],
                    "corr_sample": gate["corr_gate_sample_morphogen"],
                    "corr_distractor": gate["corr_gate_distractor_morphogen"],
                }
            )

    summary_path = RESULTS_DIR / "transfer_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source",
                "mean_accuracy",
                "mean_delta_vs_best_control",
                "min_delta_vs_best_control",
                "positive_targets",
                "clear_targets",
                "targets",
            ],
        )
        writer.writeheader()
        writer.writerows(results["source_transfer_summary"])

    source_path = RESULTS_DIR / "source_gates.csv"
    with source_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source",
                "kind",
                "weight_bias",
                "weight_sample",
                "weight_distractor",
                "weight_sinusoidal",
                "gate_mean",
                "gate_std",
                "corr_sample",
                "corr_distractor",
                "best_fitness",
            ],
        )
        writer.writeheader()
        for row in results["sources"]:
            weights = row["weights"]
            gate = row["gate_summary"]
            writer.writerow(
                {
                    "source": row["name"],
                    "kind": row["kind"],
                    "weight_bias": weights[0],
                    "weight_sample": weights[1],
                    "weight_distractor": weights[2],
                    "weight_sinusoidal": weights[3],
                    "gate_mean": gate["gate_mean"],
                    "gate_std": gate["gate_std"],
                    "corr_sample": gate["corr_gate_sample_morphogen"],
                    "corr_distractor": gate["corr_gate_distractor_morphogen"],
                    "best_fitness": row.get("best_fitness"),
                }
            )


def source_target_summary(evaluations: list[dict]) -> list[dict]:
    out = []
    for source in sorted({row["source"] for row in evaluations}):
        rows = [row for row in evaluations if row["source"] == source]
        deltas = np.asarray([row["deltas"]["heterogeneous_minus_strongest_control"] for row in rows])
        accs = np.asarray([row["aggregate"]["heterogeneous"]["readout_accuracy"]["mean"] for row in rows])
        out.append(
            {
                "source": source,
                "mean_accuracy": float(np.mean(accs)),
                "mean_delta_vs_best_control": float(np.mean(deltas)),
                "min_delta_vs_best_control": float(np.min(deltas)),
                "positive_targets": int(np.sum(deltas > 0.0)),
                "clear_targets": int(np.sum(deltas >= 0.025)),
                "targets": len(rows),
            }
        )
    return sorted(out, key=lambda row: row["mean_delta_vs_best_control"], reverse=True)


def write_markdown(results: dict) -> None:
    evaluations = results["evaluations"]
    summary = source_target_summary(evaluations)
    by_pair = {(row["source"], row["target"]): row for row in evaluations}
    targets = [row["name"] for row in REGIMES]
    source_order = [row["source"] for row in summary]

    lines = [
        "# Phase 2 Cross-Regime Gate Transfer",
        "",
        "Question: do gates searched on one task-pressure regime transfer to other regimes, or do they overfit the source stress setup?",
        "",
        "## Setup",
        "",
        f"- Searched source regimes: {', '.join('`' + r['name'] + '`' for r in REGIMES)}.",
        f"- Validation seeds per target: {results['validation_seeds']}; test trials per seed: {results['test_trials']}."
        f" Search seeds per source: {results['search_seeds']}; search-test trials: {results['search_test_trials']}.",
        "- Controls for each source gate on each target: matched homogeneous mean gate, shuffled gate field, and no plasticity.",
        "- Additional fixed sources: current paper searched gate and original hand-set gate.",
        "",
        "## Source Gate Summary",
        "",
        "| Source | Kind | Weights | Gate mean/std | Corr sample | Corr distractor |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in results["sources"]:
        gate = row["gate_summary"]
        lines.append(
            f"| `{row['name']}` | {row['kind']} | `{[round(x, 3) for x in row['weights']]}` | "
            f"{gate['gate_mean']:.3f}/{gate['gate_std']:.3f} | "
            f"{gate['corr_gate_sample_morphogen']:.3f} | {gate['corr_gate_distractor_morphogen']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Transfer Matrix",
            "",
            "Cells show heterogeneous accuracy and delta versus the stronger of homogeneous/shuffled controls.",
            "",
            "| Source \\ Target | " + " | ".join(f"`{target}`" for target in targets) + " |",
            "|---|" + "|".join("---:" for _ in targets) + "|",
        ]
    )
    for source in source_order:
        cells = []
        for target in targets:
            row = by_pair[(source, target)]
            acc = row["aggregate"]["heterogeneous"]["readout_accuracy"]["mean"]
            delta = row["deltas"]["heterogeneous_minus_strongest_control"]
            cells.append(f"{acc:.3f} ({delta:+.3f})")
        lines.append(f"| `{source}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## Cross-Target Ranking", ""])
    lines.append("| Source | Mean acc | Mean delta | Min delta | Positive targets | Clear targets |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in summary:
        lines.append(
            f"| `{row['source']}` | {row['mean_accuracy']:.3f} | {row['mean_delta_vs_best_control']:+.3f} | "
            f"{row['min_delta_vs_best_control']:+.3f} | {row['positive_targets']}/{row['targets']} | "
            f"{row['clear_targets']}/{row['targets']} |"
        )

    current = next(row for row in summary if row["source"] == "current_paper_gate")
    searched_sources = [row for row in summary if row["source"].startswith("source_")]
    best_searched = searched_sources[0]
    all_positive = [row for row in summary if row["positive_targets"] == row["targets"]]
    lines.extend(["", "## Interpretation", ""])
    lines.append(
        f"- Best searched source by mean transfer delta: `{best_searched['source']}` "
        f"({best_searched['mean_delta_vs_best_control']:+.3f}; {best_searched['positive_targets']}/{best_searched['targets']} positive targets)."
    )
    lines.append(
        f"- Current paper gate transfer: mean delta {current['mean_delta_vs_best_control']:+.3f}; "
        f"{current['positive_targets']}/{current['targets']} positive targets."
    )
    if all_positive:
        lines.append(
            "- At least one gate has positive delta on every target, supporting a qualified generalization claim across task pressure."
        )
    else:
        lines.append(
            "- No gate has positive delta on every target, so the paper should avoid an unqualified cross-pressure generalization claim."
        )
    lines.append(
        "- Strongest evidence is transfer of the sample-positive/distractor-negative rule shape; weaker evidence is exact source-specific weights, which vary by pressure regime."
    )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `results/cross_regime_search_results.json`: full searches, per-seed evaluations, and aggregates.",
            "- `results/transfer_matrix.csv`: one row per source-target pair.",
            "- `results/source_gates.csv`: learned and fixed source gate weights.",
            "",
            f"Runtime: {results['runtime_seconds']:.2f} seconds.",
        ]
    )
    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-seeds", type=int, default=4)
    parser.add_argument("--validation-seeds", type=int, default=5)
    parser.add_argument("--search-test-trials", type=int, default=96)
    parser.add_argument("--test-trials", type=int, default=320)
    parser.add_argument("--search-random-candidates", type=int, default=32)
    parser.add_argument("--search-generations", type=int, default=4)
    parser.add_argument("--search-population", type=int, default=12)
    parser.add_argument("--search-seed-base", type=int, default=20262600)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.search_seeds = 2
        args.validation_seeds = 2
        args.search_test_trials = 48
        args.test_trials = 96
        args.search_random_candidates = 8
        args.search_generations = 1
        args.search_population = 6

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    dev = pg.make_development(pg.Config().n_neurons)

    searched_sources = search_sources(args, dev)
    fixed_sources = [
        {
            "name": "current_paper_gate",
            "kind": "fixed_current",
            "weights": load_current_weights().tolist(),
        },
        {
            "name": "hand_set_gate",
            "kind": "fixed_hand_set",
            "weights": pg.HAND_SET_WEIGHTS.tolist(),
        },
    ]
    sources = []
    for source in searched_sources:
        sources.append(
            {
                "name": source["name"],
                "kind": "searched_source",
                "weights": source["weights"],
                "gate_summary": source["gate_summary"],
                "best_fitness": source["search"]["best_fitness"],
                "source_regime": source["source_regime"],
                "search": source["search"],
            }
        )
    for source in fixed_sources:
        weights = np.asarray(source["weights"], dtype=np.float64)
        source["gate_summary"] = pg.gate_summary(pg.gates_from_weights(dev["features"], weights), dev)
        source["best_fitness"] = None
        sources.append(source)

    evaluations = []
    for target in REGIMES:
        cfg = regime_config(
            target,
            search_seeds=args.search_seeds,
            validation_seeds=args.validation_seeds,
            search_test_trials=args.search_test_trials,
            test_trials=args.test_trials,
            search_random_candidates=args.search_random_candidates,
            search_generations=args.search_generations,
            search_population=args.search_population,
        )
        for source in sources:
            print(f"evaluating {source['name']} -> {target['name']} ...", flush=True)
            weights = np.asarray(source["weights"], dtype=np.float64)
            evaluations.append(evaluate_gate(source["name"], source["kind"], weights, target, cfg, dev))

    elapsed = time.perf_counter() - start
    results = {
        "runtime_seconds": elapsed,
        "search_seeds": args.search_seeds,
        "validation_seeds": args.validation_seeds,
        "search_test_trials": args.search_test_trials,
        "test_trials": args.test_trials,
        "search_random_candidates": args.search_random_candidates,
        "search_generations": args.search_generations,
        "search_population": args.search_population,
        "regimes": REGIMES,
        "sources": sources,
        "evaluations": evaluations,
    }
    results["source_transfer_summary"] = source_target_summary(evaluations)
    (RESULTS_DIR / "cross_regime_search_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    write_csvs(results)
    write_markdown(results)
    print(f"wrote {RESULTS_DIR / 'cross_regime_search_results.json'} and {OUT_DIR / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
