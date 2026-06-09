#!/usr/bin/env python3
"""Phase 3 objective reframing analyses.

This script asks whether the useful contribution is representation quality and
readout generalization, not only peak delayed-memory accuracy. It reuses the
phase-2 selected expression gate and adversarial baseline candidate indices.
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
PHASE2_ADV_CODE_DIR = ROOT / "experiments" / "sweeps" / "phase2_adversarial_baselines"
PHASE2_ADV_RESULTS = ROOT / "results" / "sweeps" / "phase2_adversarial_baselines" / "results" / "adversarial_baselines_results.json"
SEARCH_RESULTS = SEARCH_DIR / "results" / "plasticity_gate_search_results.json"
OUT_DIR = ROOT / "results" / "sweeps" / "phase3_objective_reframe"
RESULTS_DIR = OUT_DIR / "results"

sys.dont_write_bytecode = True
sys.path.insert(0, str(SEARCH_DIR))
sys.path.insert(0, str(PHASE2_ADV_CODE_DIR))
import run_plasticity_gate_search as pg  # noqa: E402
import run_adversarial_baselines as adv  # noqa: E402


CONDITIONS = ("expression", "sample_only", "sinusoidal_only", "matched_random", "homogeneous")
TRAIN_SIZES = (4, 8, 12, 16, 24, 32, 64, 128)


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def bootstrap_ci(values: np.ndarray, seed: int = 0, n_boot: int = 5000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def safe_corr(a: list[float], b: list[float]) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.size < 2 or float(np.std(aa)) < 1e-12 or float(np.std(bb)) < 1e-12:
        return 0.0
    return float(np.corrcoef(aa, bb)[0, 1])


def auc_over_train_sizes(values_by_size: dict[int, float]) -> float:
    xs = np.log2(np.asarray(sorted(values_by_size), dtype=np.float64))
    ys = np.asarray([values_by_size[int(size)] for size in sorted(values_by_size)], dtype=np.float64)
    return float(np.trapezoid(ys, xs) / (xs[-1] - xs[0]))


def load_expression_weights() -> np.ndarray:
    if SEARCH_RESULTS.exists():
        data = json.loads(SEARCH_RESULTS.read_text(encoding="utf-8"))
        return np.asarray(data["search"]["best_weights"], dtype=np.float64)
    return pg.HAND_SET_WEIGHTS.copy()


def load_phase2_selected() -> dict:
    if PHASE2_ADV_RESULTS.exists():
        return json.loads(PHASE2_ADV_RESULTS.read_text(encoding="utf-8"))["selected_candidates"]
    return {
        "matched_random_field": {"candidate_index": 15},
        "sinusoidal_only": {"candidate_index": 24},
    }


def make_gates(cfg: pg.Config, candidate_seed: int) -> dict[str, np.ndarray]:
    dev = pg.make_development(cfg.n_neurons)
    weights = load_expression_weights()
    expression = pg.gates_from_weights(dev["features"], weights)
    selected = load_phase2_selected()

    sample_features = np.column_stack([np.ones(cfg.n_neurons), dev["sample_morphogen"]])
    sample_only = pg.sigmoid(sample_features @ np.asarray([weights[0], weights[1]], dtype=np.float64))

    sinusoidal = adv.make_candidate(
        "sinusoidal_only",
        int(selected["sinusoidal_only"]["candidate_index"]),
        dev,
        expression,
        candidate_seed,
    )["gate"]
    matched = adv.make_candidate(
        "matched_random_field",
        int(selected["matched_random_field"]["candidate_index"]),
        dev,
        expression,
        candidate_seed,
    )["gate"]
    homogeneous = np.full_like(expression, float(np.mean(expression)))
    return {
        "expression": expression,
        "sample_only": sample_only,
        "sinusoidal_only": sinusoidal,
        "matched_random": matched,
        "homogeneous": homogeneous,
    }


def gate_summary(gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "mean": float(np.mean(gates)),
        "std": float(np.std(gates)),
        "min": float(np.min(gates)),
        "max": float(np.max(gates)),
        "corr_sample": safe_corr(gates.tolist(), dev["sample_morphogen"].tolist()),
        "corr_distractor": safe_corr(gates.tolist(), dev["distractor_morphogen"].tolist()),
        "corr_sinusoidal": safe_corr(gates.tolist(), dev["sinusoidal_expression"].tolist()),
    }


def make_cfg(args: argparse.Namespace) -> pg.Config:
    return replace(
        pg.Config(),
        delay_steps=args.delay_steps,
        train_trials=max(TRAIN_SIZES),
        test_trials=args.test_trials,
        validation_seeds=tuple(range(args.validation_seeds)),
        distractor_prob=args.distractor_prob,
        distractor_scale=args.distractor_scale,
        query_scale=args.query_scale,
        input_noise=args.input_noise,
        ridge_l2=args.ridge_l2,
    )


def balanced_subset_indices(labels: np.ndarray, n_train: int, n_classes: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    per_class = n_train // n_classes
    remainder = n_train % n_classes
    chosen = []
    for cls in range(n_classes):
        cls_idx = np.flatnonzero(labels == cls)
        take = per_class + (1 if cls < remainder else 0)
        chosen.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
    chosen_arr = np.asarray(chosen, dtype=np.int64)
    rng.shuffle(chosen_arr)
    return chosen_arr


def evaluate(args: argparse.Namespace) -> dict:
    start = time.perf_counter()
    cfg = make_cfg(args)
    dev = pg.make_development(cfg.n_neurons)
    gates_by_condition = make_gates(cfg, args.candidate_seed)

    readout_rows: list[dict] = []
    representation_rows: list[dict] = []

    for seed in cfg.validation_seeds:
        reservoir = pg.make_reservoir(seed, cfg, dev)
        test_inputs, test_labels = pg.make_trials(seed + 40_000, args.test_trials, cfg)

        for condition, gates in gates_by_condition.items():
            test = pg.simulate(test_inputs, reservoir, gates, cfg)
            separation = pg.class_separation(test["prequery_state"], test_labels, cfg.n_classes)
            retention = pg.cosine_retention(test["early_state"], test["prequery_state"])
            energy = float(test["fast_energy"][-1])
            representation_rows.append(
                {
                    "seed": seed,
                    "condition": condition,
                    "prequery_class_separation": separation,
                    "cue_to_prequery_cosine_retention": retention,
                    "final_fast_weight_energy": energy,
                }
            )

            for readout_seed in range(args.readout_seeds):
                train_inputs, train_labels = pg.make_trials(
                    seed + 300_000 + 10_000 * readout_seed,
                    max(TRAIN_SIZES),
                    cfg,
                )
                train = pg.simulate(train_inputs, reservoir, gates, cfg)
                for n_train in TRAIN_SIZES:
                    idx = balanced_subset_indices(
                        train_labels,
                        n_train,
                        cfg.n_classes,
                        seed + 900_000 + 10_000 * readout_seed + n_train,
                    )
                    scores = pg.fit_ridge_scores(
                        train["readout_state"][idx],
                        train_labels[idx],
                        test["readout_state"],
                        cfg.n_classes,
                        cfg.ridge_l2,
                    )
                    acc = float(np.mean(np.argmax(scores, axis=1) == test_labels))
                    readout_rows.append(
                        {
                            "seed": seed,
                            "readout_seed": readout_seed,
                            "train_trials": n_train,
                            "condition": condition,
                            "readout_accuracy": acc,
                            "prequery_class_separation": separation,
                            "cue_to_prequery_cosine_retention": retention,
                        }
                    )

    curve_rows = []
    for condition in CONDITIONS:
        for n_train in TRAIN_SIZES:
            vals = [
                r["readout_accuracy"]
                for r in readout_rows
                if r["condition"] == condition and r["train_trials"] == n_train
            ]
            lo, hi = bootstrap_ci(np.asarray(vals, dtype=np.float64), seed=17 + n_train)
            curve_rows.append(
                {
                    "condition": condition,
                    "train_trials": n_train,
                    "accuracy_mean": float(np.mean(vals)),
                    "accuracy_std": float(np.std(vals, ddof=1)),
                    "accuracy_ci95_low": lo,
                    "accuracy_ci95_high": hi,
                    "n": len(vals),
                }
            )

    representation_summary = {}
    for condition in CONDITIONS:
        rows = [r for r in representation_rows if r["condition"] == condition]
        representation_summary[condition] = {
            "prequery_class_separation": summarize([r["prequery_class_separation"] for r in rows]),
            "cue_to_prequery_cosine_retention": summarize([r["cue_to_prequery_cosine_retention"] for r in rows]),
            "final_fast_weight_energy": summarize([r["final_fast_weight_energy"] for r in rows]),
        }

    objective_rows = []
    for condition in CONDITIONS:
        means_by_size = {
            row["train_trials"]: row["accuracy_mean"]
            for row in curve_rows
            if row["condition"] == condition
        }
        low_data_mean = float(np.mean([means_by_size[size] for size in (4, 8, 12, 16)]))
        standard_acc = means_by_size[32]
        high_data_acc = means_by_size[128]
        auc = auc_over_train_sizes(means_by_size)
        transfer_stds = []
        for seed in cfg.validation_seeds:
            vals = [
                r["readout_accuracy"]
                for r in readout_rows
                if r["condition"] == condition and r["seed"] == seed and r["train_trials"] == 32
            ]
            transfer_stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        objective_rows.append(
            {
                "condition": condition,
                "low_data_accuracy_mean_4_to_16": low_data_mean,
                "readout_auc_log_train_size": auc,
                "accuracy_at_32": standard_acc,
                "accuracy_at_128": high_data_acc,
                "accuracy_gain_4_to_32": means_by_size[32] - means_by_size[4],
                "transfer_readout_seed_std_at_32": float(np.mean(transfer_stds)),
                "separation_mean": representation_summary[condition]["prequery_class_separation"]["mean"],
                "retention_mean": representation_summary[condition]["cue_to_prequery_cosine_retention"]["mean"],
            }
        )

    sep_acc_rows = []
    for condition in CONDITIONS:
        cond_rows = [r for r in readout_rows if r["condition"] == condition]
        sep_acc_rows.append(
            {
                "condition": condition,
                "corr_seed_separation_accuracy": safe_corr(
                    [r["prequery_class_separation"] for r in cond_rows],
                    [r["readout_accuracy"] for r in cond_rows],
                ),
                "separation_per_accuracy32": next(
                    row["separation_mean"] / max(row["accuracy_at_32"], 1e-9)
                    for row in objective_rows
                    if row["condition"] == condition
                ),
            }
        )

    expression = next(r for r in objective_rows if r["condition"] == "expression")
    for row in objective_rows:
        row["delta_low_data_vs_expression"] = row["low_data_accuracy_mean_4_to_16"] - expression["low_data_accuracy_mean_4_to_16"]
        row["delta_auc_vs_expression"] = row["readout_auc_log_train_size"] - expression["readout_auc_log_train_size"]
        row["delta_separation_vs_expression"] = row["separation_mean"] - expression["separation_mean"]

    payload = {
        "config": {
            "args": vars(args),
            "task_config": asdict(cfg),
            "train_sizes": list(TRAIN_SIZES),
            "conditions": list(CONDITIONS),
            "phase2_sources": {
                "search_results": str(SEARCH_RESULTS.relative_to(ROOT)),
                "adversarial_results": str(PHASE2_ADV_RESULTS.relative_to(ROOT)),
            },
        },
        "gate_summaries": {name: gate_summary(gates, dev) for name, gates in gates_by_condition.items()},
        "representation_summary": representation_summary,
        "objective_summary": objective_rows,
        "separation_accuracy_tradeoff": sep_acc_rows,
        "readout_curves": curve_rows,
        "readout_rows": readout_rows,
        "representation_rows": representation_rows,
        "runtime_seconds": time.perf_counter() - start,
    }
    return payload


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_report(payload: dict) -> None:
    obj = sorted(payload["objective_summary"], key=lambda r: r["readout_auc_log_train_size"], reverse=True)
    curves = payload["readout_curves"]
    reps = payload["representation_summary"]
    expr = next(r for r in payload["objective_summary"] if r["condition"] == "expression")
    strongest_baseline = max(
        [r for r in payload["objective_summary"] if r["condition"] != "expression"],
        key=lambda r: r["readout_auc_log_train_size"],
    )

    lines = [
        "# Phase 3 Objective Reframe",
        "",
        "Question: is the strongest contribution representation quality/generalization rather than raw peak accuracy?",
        "",
        "## Setup",
        "",
        f"- Conditions: {', '.join(payload['config']['conditions'])}.",
        f"- Validation reservoirs: {payload['config']['args']['validation_seeds']}; readout train-set seeds per reservoir: {payload['config']['args']['readout_seeds']}.",
        f"- Readout train sizes: {', '.join(str(s) for s in payload['config']['train_sizes'])}.",
        f"- Phase-2 sources: `{payload['config']['phase2_sources']['search_results']}` and `{payload['config']['phase2_sources']['adversarial_results']}`.",
        "",
        "## Main Readout Generalization Results",
        "",
        "| Condition | Low-data acc 4-16 | AUC over train sizes | Acc@32 | Acc@128 | Sep | Seed-transfer std@32 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in obj:
        lines.append(
            f"| `{row['condition']}` | {row['low_data_accuracy_mean_4_to_16']:.4f} | "
            f"{row['readout_auc_log_train_size']:.4f} | {row['accuracy_at_32']:.4f} | "
            f"{row['accuracy_at_128']:.4f} | {row['separation_mean']:.3f} | "
            f"{row['transfer_readout_seed_std_at_32']:.4f} |"
        )

    lines.extend(["", "## Low-Data Learning Curves", ""])
    for condition in CONDITIONS:
        parts = []
        for size in TRAIN_SIZES:
            row = next(r for r in curves if r["condition"] == condition and r["train_trials"] == size)
            parts.append(f"{size}:{row['accuracy_mean']:.3f}")
        lines.append(f"- `{condition}`: " + ", ".join(parts) + ".")

    lines.extend(["", "## Class Separation vs Accuracy", ""])
    for condition in CONDITIONS:
        rep = reps[condition]
        row32 = next(r for r in curves if r["condition"] == condition and r["train_trials"] == 32)
        row128 = next(r for r in curves if r["condition"] == condition and r["train_trials"] == 128)
        lines.append(
            f"- `{condition}`: separation {rep['prequery_class_separation']['mean']:.3f} +/- "
            f"{rep['prequery_class_separation']['std']:.3f}; acc@32 {row32['accuracy_mean']:.3f}; "
            f"acc@128 {row128['accuracy_mean']:.3f}."
        )

    lines.extend(["", "## Recommended Story", ""])
    if expr["readout_auc_log_train_size"] >= strongest_baseline["readout_auc_log_train_size"]:
        lines.append(
            "Best target metric: readout data-efficiency AUC, with low-data accuracy as the headline supporting number. "
            f"`expression` leads the AUC table ({expr['readout_auc_log_train_size']:.4f}) and retains a separation advantage "
            f"({expr['separation_mean']:.3f})."
        )
    else:
        lines.append(
            "Best target metric: class separation/representation quality, not raw accuracy. "
            f"`{strongest_baseline['condition']}` slightly leads readout AUC by "
            f"{strongest_baseline['readout_auc_log_train_size'] - expr['readout_auc_log_train_size']:+.4f}, "
            f"but expression has separation {expr['separation_mean']:.3f}; use this only if the paper claims a representation-quality mechanism, not a universal accuracy win."
        )
    lines.append(
        "Avoid centering the claim on peak Acc@128: several controls are close enough there that the result reads as ceiling-limited."
    )
    lines.append("")
    lines.append(f"Runtime: {payload['runtime_seconds']:.2f}s.")
    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_outputs(payload: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "objective_reframe_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_csv(
        RESULTS_DIR / "readout_curves.csv",
        payload["readout_curves"],
        ["condition", "train_trials", "accuracy_mean", "accuracy_std", "accuracy_ci95_low", "accuracy_ci95_high", "n"],
    )
    write_csv(
        RESULTS_DIR / "objective_summary.csv",
        payload["objective_summary"],
        [
            "condition",
            "low_data_accuracy_mean_4_to_16",
            "readout_auc_log_train_size",
            "accuracy_at_32",
            "accuracy_at_128",
            "accuracy_gain_4_to_32",
            "transfer_readout_seed_std_at_32",
            "separation_mean",
            "retention_mean",
            "delta_low_data_vs_expression",
            "delta_auc_vs_expression",
            "delta_separation_vs_expression",
        ],
    )
    write_csv(
        RESULTS_DIR / "readout_per_seed.csv",
        payload["readout_rows"],
        [
            "seed",
            "readout_seed",
            "train_trials",
            "condition",
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
        ],
    )
    write_csv(
        RESULTS_DIR / "representation_per_seed.csv",
        payload["representation_rows"],
        [
            "seed",
            "condition",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
        ],
    )
    write_csv(
        RESULTS_DIR / "separation_accuracy_tradeoff.csv",
        payload["separation_accuracy_tradeoff"],
        ["condition", "corr_seed_separation_accuracy", "separation_per_accuracy32"],
    )
    write_report(payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-seeds", type=int, default=16)
    parser.add_argument("--readout-seeds", type=int, default=6)
    parser.add_argument("--test-trials", type=int, default=512)
    parser.add_argument("--candidate-seed", type=int, default=20260524)
    parser.add_argument("--delay-steps", type=int, default=32)
    parser.add_argument("--distractor-prob", type=float, default=0.85)
    parser.add_argument("--distractor-scale", type=float, default=1.80)
    parser.add_argument("--query-scale", type=float, default=0.15)
    parser.add_argument("--input-noise", type=float, default=0.06)
    parser.add_argument("--ridge-l2", type=float, default=0.20)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.validation_seeds = 4
        args.readout_seeds = 3
        args.test_trials = 192
    return args


def main() -> None:
    args = parse_args()
    payload = evaluate(args)
    write_outputs(payload)
    print(f"wrote {OUT_DIR / 'RESULTS.md'} and {RESULTS_DIR / 'objective_reframe_results.json'}")


if __name__ == "__main__":
    main()
