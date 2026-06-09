#!/usr/bin/env python3
"""Phase 2 search for modestly richer developmental plasticity gate rules."""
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
BASE_DIR = ROOT / "experiments" / "prototypes"
sys.path.insert(0, str(BASE_DIR))
import run_plasticity_gate_search as base  # noqa: E402

OUT = ROOT / "results" / "sweeps" / "phase2_better_gate_search"
PAPER_WEIGHTS = np.asarray(
    [-0.060368310468204275, 5.279707429822912, -2.593848456896162, -1.3780430903862113],
    dtype=np.float64,
)


def feature_matrix(dev: dict[str, np.ndarray], kind: str) -> tuple[np.ndarray, list[str]]:
    x = dev["position"]
    sample = dev["sample_morphogen"]
    distractor = dev["distractor_morphogen"]
    sinusoid = dev["sinusoidal_expression"]
    grad_sample = np.gradient(sample, x)
    grad_distractor = np.gradient(distractor, x)
    grad_sample /= np.max(np.abs(grad_sample)) + 1e-9
    grad_distractor /= np.max(np.abs(grad_distractor)) + 1e-9

    if kind == "paper4":
        return dev["features"], list(base.FEATURE_NAMES)
    if kind == "ext8":
        names = [
            "bias",
            "sample_morphogen",
            "distractor_morphogen",
            "position",
            "position_sq",
            "sample_times_distractor",
            "grad_sample_morphogen",
            "grad_distractor_morphogen",
        ]
        feats = np.column_stack(
            [
                np.ones_like(x),
                sample,
                distractor,
                x,
                x * x,
                sample * distractor,
                grad_sample,
                grad_distractor,
            ]
        )
        return feats, names
    if kind == "ext8_plus_sinus":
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
            [
                np.ones_like(x),
                sample,
                distractor,
                sinusoid,
                x,
                x * x,
                sample * distractor,
                grad_sample - grad_distractor,
            ]
        )
        return feats, names
    raise ValueError(f"unknown feature set {kind!r}")


def sigmoid_from(feats: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return base.sigmoid(feats @ np.asarray(weights, dtype=np.float64))


def simulate_two_gate(
    inputs: np.ndarray,
    reservoir: dict[str, np.ndarray],
    trace_gates: np.ndarray,
    fast_gates: np.ndarray,
    cfg: base.Config,
) -> dict[str, np.ndarray]:
    if fast_gates is None:
        fast_gates = trace_gates
    batch, t_steps, _ = inputs.shape
    n = cfg.n_neurons
    h = np.zeros((batch, n), dtype=np.float64)
    fast = np.zeros((batch, n, n), dtype=np.float64)
    trace = np.zeros((batch, n), dtype=np.float64)
    fast_outer = np.outer(fast_gates, fast_gates)
    states = np.zeros((batch, t_steps, n), dtype=np.float64)
    fast_energy = np.zeros(t_steps, dtype=np.float64)

    for t in range(t_steps):
        recurrent = h @ reservoir["w_rec"].T
        plastic = np.einsum("bij,bj->bi", fast, h, optimize=True)
        drive = inputs[:, t, :] @ reservoir["w_in"].T
        h_new = np.tanh(recurrent + plastic + cfg.trace_gain * trace + drive + reservoir["bias"])
        h = (1.0 - cfg.leak) * h + cfg.leak * h_new
        states[:, t, :] = h

        hebb = np.einsum("bi,bj->bij", h, h, optimize=True)
        fast = cfg.fast_decay * fast + (cfg.fast_lr / n) * hebb * fast_outer
        trace = cfg.fast_decay * trace + cfg.trace_lr * h * trace_gates
        fast_energy[t] = float(np.mean(np.linalg.norm(fast, axis=(1, 2))))

    return {
        "readout_state": states[:, -1, :],
        "prequery_state": states[:, -2, :],
        "early_state": states[:, 1, :],
        "fast_energy": fast_energy,
    }


def metrics_for_gates(
    bundles: list[base.TaskBundle],
    cfg: base.Config,
    trace_gates: np.ndarray,
    fast_gates: np.ndarray | None = None,
) -> dict[str, float]:
    if fast_gates is None:
        fast_gates = trace_gates
    accs, seps, rets, energies = [], [], [], []
    for bundle in bundles:
        train = simulate_two_gate(bundle.train_inputs, bundle.reservoir, trace_gates, fast_gates, cfg)
        test = simulate_two_gate(bundle.test_inputs, bundle.reservoir, trace_gates, fast_gates, cfg)
        accs.append(base.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg))
        seps.append(base.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes))
        rets.append(base.cosine_retention(test["early_state"], test["prequery_state"]))
        energies.append(float(test["fast_energy"][-1]))
    return {
        "readout_accuracy": float(np.mean(accs)),
        "prequery_class_separation": float(np.mean(seps)),
        "cue_to_prequery_cosine_retention": float(np.mean(rets)),
        "final_fast_weight_energy": float(np.mean(energies)),
    }


def gate_summary(gates: np.ndarray, dev: dict[str, np.ndarray]) -> dict[str, float]:
    return base.gate_summary(gates, dev) | {
        "l1": float(np.sum(np.abs(gates))),
        "active_fraction_gt_0p5": float(np.mean(gates > 0.5)),
    }


def candidate_gates(
    weights: np.ndarray,
    feats: np.ndarray,
    two_gate: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    if not two_gate:
        return sigmoid_from(feats, weights), None
    half = weights.shape[0] // 2
    return sigmoid_from(feats, weights[:half]), sigmoid_from(feats, weights[half:])


def fitness(
    weights: np.ndarray,
    feats: np.ndarray,
    dev: dict[str, np.ndarray],
    bundles: list[base.TaskBundle],
    cfg: base.Config,
    two_gate: bool,
    l1_coeff: float,
    sep_weight: float,
) -> float:
    trace_g, fast_g = candidate_gates(weights, feats, two_gate)
    m = metrics_for_gates(bundles, cfg, trace_g, fast_g)
    mean_gate = 0.5 * (float(np.mean(trace_g)) + float(np.mean(fast_g)) if fast_g is not None else 2.0 * float(np.mean(trace_g)))
    std_gate = 0.5 * (float(np.std(trace_g)) + float(np.std(fast_g)) if fast_g is not None else 2.0 * float(np.std(trace_g)))
    boundary_penalty = max(0.0, 0.08 - mean_gate) + max(0.0, mean_gate - 0.82)
    variance_penalty = max(0.0, 0.12 - std_gate)
    l1 = float(np.mean(np.abs(weights)))
    l2 = float(np.mean(weights * weights))
    return (
        m["readout_accuracy"]
        + sep_weight * math.tanh(m["prequery_class_separation"] / 2.0)
        + 0.010 * m["cue_to_prequery_cosine_retention"]
        - 0.30 * boundary_penalty
        - 0.35 * variance_penalty
        - l1_coeff * l1
        - 0.00035 * l2
    )


def search_rule(
    name: str,
    feature_kind: str,
    dev: dict[str, np.ndarray],
    bundles: list[base.TaskBundle],
    cfg: base.Config,
    seed: int,
    two_gate: bool,
    l1_coeff: float,
    sep_weight: float,
    random_candidates: int,
    generations: int,
    population: int,
) -> dict:
    rng = np.random.default_rng(seed)
    feats, names = feature_matrix(dev, feature_kind)
    dim = feats.shape[1] * (2 if two_gate else 1)
    candidates = []
    if feature_kind == "paper4" and not two_gate:
        candidates.extend([PAPER_WEIGHTS.copy(), base.HAND_SET_WEIGHTS.copy(), np.zeros(dim)])
    else:
        projected = np.zeros(dim)
        projected[: min(4, feats.shape[1])] = PAPER_WEIGHTS[: min(4, feats.shape[1])]
        if two_gate:
            projected[feats.shape[1] : feats.shape[1] + min(4, feats.shape[1])] = PAPER_WEIGHTS[: min(4, feats.shape[1])]
        candidates.extend([projected, np.zeros(dim)])
    while len(candidates) < random_candidates:
        candidates.append(rng.normal(0.0, rng.choice([0.75, 1.5, 2.5]), size=dim))

    scored = []
    best_w = candidates[0].copy()
    best_f = -1e9
    evals = 0
    for cand in candidates:
        cand = np.clip(cand, -8.0, 8.0)
        f = fitness(cand, feats, dev, bundles, cfg, two_gate, l1_coeff, sep_weight)
        evals += 1
        scored.append((f, cand.copy()))
        if f > best_f:
            best_f, best_w = f, cand.copy()
    scored.sort(key=lambda item: item[0], reverse=True)
    elite_n = max(2, population // 4)
    mean = np.mean([w for _, w in scored[:elite_n]], axis=0)
    sigma = np.full(dim, 1.15)
    trace = [{"generation": 0, "evaluations": evals, "best_fitness": float(best_f)}]

    for gen in range(generations):
        gen_scored = []
        pop = rng.normal(mean, sigma, size=(population, dim))
        pop[0] = best_w
        for cand in pop:
            cand = np.clip(cand, -8.0, 8.0)
            f = fitness(cand, feats, dev, bundles, cfg, two_gate, l1_coeff, sep_weight)
            evals += 1
            gen_scored.append((f, cand.copy()))
            if f > best_f:
                best_f, best_w = f, cand.copy()
        gen_scored.sort(key=lambda item: item[0], reverse=True)
        elites = np.asarray([w for _, w in gen_scored[:elite_n]])
        mean = 0.70 * np.mean(elites, axis=0) + 0.30 * best_w
        sigma = np.maximum(0.18, 0.70 * sigma + 0.30 * np.std(elites, axis=0))
        trace.append({"generation": gen + 1, "evaluations": evals, "best_fitness": float(best_f)})

    trace_g, fast_g = candidate_gates(best_w, feats, two_gate)
    return {
        "name": name,
        "feature_kind": feature_kind,
        "feature_names": names,
        "two_gate": two_gate,
        "l1_coeff": l1_coeff,
        "sep_weight": sep_weight,
        "evaluations": evals,
        "best_fitness": float(best_f),
        "weights": best_w.tolist(),
        "trace_gate_summary": gate_summary(trace_g, dev),
        "fast_gate_summary": gate_summary(fast_g if fast_g is not None else trace_g, dev),
        "optimizer_trace": trace,
    }


def per_seed_eval(
    rules: list[dict],
    dev: dict[str, np.ndarray],
    bundles: list[base.TaskBundle],
    cfg: base.Config,
) -> tuple[list[dict], dict]:
    paper_gates = sigmoid_from(dev["features"], PAPER_WEIGHTS)
    per_seed = []
    for bundle in bundles:
        row = {"seed": bundle.seed, "conditions": {}}
        named_gates: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
            "paper_rule": (paper_gates, None),
            "no_plasticity": (np.zeros_like(paper_gates), None),
        }
        for rule in rules:
            feats, _ = feature_matrix(dev, rule["feature_kind"])
            named_gates[rule["name"]] = candidate_gates(np.asarray(rule["weights"]), feats, rule["two_gate"])
        for name, (trace_g, fast_g) in named_gates.items():
            train = simulate_two_gate(bundle.train_inputs, bundle.reservoir, trace_g, fast_g, cfg)
            test = simulate_two_gate(bundle.test_inputs, bundle.reservoir, trace_g, fast_g, cfg)
            row["conditions"][name] = {
                "readout_accuracy": base.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg),
                "prequery_class_separation": base.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes),
                "cue_to_prequery_cosine_retention": base.cosine_retention(test["early_state"], test["prequery_state"]),
                "final_fast_weight_energy": float(test["fast_energy"][-1]),
                "gate_mean": float(np.mean(trace_g)),
                "gate_std": float(np.std(trace_g)),
            }
        for rule in rules:
            trace_g, fast_g = named_gates[rule["name"]]
            rng = np.random.default_rng(bundle.seed + 20_000)
            shuffled_trace = trace_g.copy()
            rng.shuffle(shuffled_trace)
            if fast_g is None:
                shuffled_fast = None
            else:
                shuffled_fast = fast_g.copy()
                rng.shuffle(shuffled_fast)
            matched = base.matched_random_gate_field(trace_g, bundle.seed)
            matched_fast = None if fast_g is None else base.matched_random_gate_field(fast_g, bundle.seed + 1)
            for suffix, tg, fg in (
                ("homogeneous", np.full_like(trace_g, float(np.mean(trace_g))), None if fast_g is None else np.full_like(fast_g, float(np.mean(fast_g)))),
                ("shuffled", shuffled_trace, shuffled_fast),
                ("random_gate_field", matched, matched_fast),
            ):
                cname = f"{rule['name']}__{suffix}"
                train = simulate_two_gate(bundle.train_inputs, bundle.reservoir, tg, fg, cfg)
                test = simulate_two_gate(bundle.test_inputs, bundle.reservoir, tg, fg, cfg)
                row["conditions"][cname] = {
                    "readout_accuracy": base.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg),
                    "prequery_class_separation": base.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes),
                    "cue_to_prequery_cosine_retention": base.cosine_retention(test["early_state"], test["prequery_state"]),
                    "final_fast_weight_energy": float(test["fast_energy"][-1]),
                    "gate_mean": float(np.mean(tg)),
                    "gate_std": float(np.std(tg)),
                }
        per_seed.append(row)

    conditions = sorted(per_seed[0]["conditions"])
    aggregate: dict[str, dict[str, dict[str, float]]] = {}
    for condition in conditions:
        aggregate[condition] = {}
        for metric in (
            "readout_accuracy",
            "prequery_class_separation",
            "cue_to_prequery_cosine_retention",
            "final_fast_weight_energy",
        ):
            vals = [r["conditions"][condition][metric] for r in per_seed]
            aggregate[condition][metric] = base.summarize(vals)
    return per_seed, aggregate


def write_csv(path: Path, rules: list[dict], aggregate: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rule",
                "feature_kind",
                "two_gate",
                "l1_coeff",
                "sep_weight",
                "accuracy_mean",
                "accuracy_std",
                "separation_mean",
                "retention_mean",
                "delta_acc_vs_paper",
                "delta_sep_vs_paper",
                "delta_acc_vs_homogeneous",
                "delta_acc_vs_shuffled",
                "delta_acc_vs_random_gate",
                "best_fitness",
                "evaluations",
            ],
        )
        writer.writeheader()
        paper = aggregate["paper_rule"]
        for rule in rules:
            agg = aggregate[rule["name"]]
            writer.writerow(
                {
                    "rule": rule["name"],
                    "feature_kind": rule["feature_kind"],
                    "two_gate": rule["two_gate"],
                    "l1_coeff": rule["l1_coeff"],
                    "sep_weight": rule["sep_weight"],
                    "accuracy_mean": agg["readout_accuracy"]["mean"],
                    "accuracy_std": agg["readout_accuracy"]["std"],
                    "separation_mean": agg["prequery_class_separation"]["mean"],
                    "retention_mean": agg["cue_to_prequery_cosine_retention"]["mean"],
                    "delta_acc_vs_paper": agg["readout_accuracy"]["mean"] - paper["readout_accuracy"]["mean"],
                    "delta_sep_vs_paper": agg["prequery_class_separation"]["mean"] - paper["prequery_class_separation"]["mean"],
                    "delta_acc_vs_homogeneous": agg["readout_accuracy"]["mean"] - aggregate[f"{rule['name']}__homogeneous"]["readout_accuracy"]["mean"],
                    "delta_acc_vs_shuffled": agg["readout_accuracy"]["mean"] - aggregate[f"{rule['name']}__shuffled"]["readout_accuracy"]["mean"],
                    "delta_acc_vs_random_gate": agg["readout_accuracy"]["mean"] - aggregate[f"{rule['name']}__random_gate_field"]["readout_accuracy"]["mean"],
                    "best_fitness": rule["best_fitness"],
                    "evaluations": rule["evaluations"],
                }
            )


def write_per_seed_csv(path: Path, per_seed: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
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
        for seed_row in per_seed:
            for condition, metrics in sorted(seed_row["conditions"].items()):
                writer.writerow(
                    {
                        "seed": seed_row["seed"],
                        "condition": condition,
                        "readout_accuracy": metrics["readout_accuracy"],
                        "prequery_class_separation": metrics["prequery_class_separation"],
                        "cue_to_prequery_cosine_retention": metrics["cue_to_prequery_cosine_retention"],
                        "final_fast_weight_energy": metrics["final_fast_weight_energy"],
                        "gate_mean": metrics["gate_mean"],
                        "gate_std": metrics["gate_std"],
                    }
                )


def write_results_md(path: Path, results: dict) -> None:
    aggregate = results["aggregate"]
    rows = results["summary_rows"]
    best = max(rows, key=lambda r: (r["accuracy_mean"], r["separation_mean"]))
    paper = aggregate["paper_rule"]
    lines = [
        "# Phase 2 Better Gate Search",
        "",
        "Goal: test whether modestly richer gate families improve on the current paper 4-feature sigmoid without dropping the usual controls.",
        "",
        "## Settings",
        "",
        f"- Search seeds per rule: {len(results['config']['search_seeds'])}; validation seeds: {len(results['config']['validation_seeds'])}.",
        f"- Search budget per rule: {results['search_budget']['random_candidates']} random candidates plus {results['search_budget']['generations']} ES generations x {results['search_budget']['population']} population.",
        f"- Validation trials per seed: {results['config']['test_trials']}; search trials per seed: {results['config']['search_test_trials']}.",
        "",
        "## Validated Rules",
        "",
        "| Rule | Acc | Delta vs paper | Sep | Delta vs hom | Delta vs shuf | Delta vs rand | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(rows, key=lambda r: r["accuracy_mean"], reverse=True):
        lines.append(
            f"| `{row['rule']}` | {row['accuracy_mean']:.3f} +/- {row['accuracy_std']:.3f} | "
            f"{row['delta_acc_vs_paper']:+.3f} | {row['separation_mean']:.3f} | "
            f"{row['delta_acc_vs_homogeneous']:+.3f} | {row['delta_acc_vs_shuffled']:+.3f} | "
            f"{row['delta_acc_vs_random_gate']:+.3f} | {row['notes']} |"
        )
    lines.extend(
        [
            "",
            "## Current Paper Rule",
            "",
            f"- Accuracy: {paper['readout_accuracy']['mean']:.3f} +/- {paper['readout_accuracy']['std']:.3f}.",
            f"- Class separation: {paper['prequery_class_separation']['mean']:.3f} +/- {paper['prequery_class_separation']['std']:.3f}.",
            "",
            "## Recommendation",
            "",
        ]
    )
    if best["delta_acc_vs_paper"] > 0.01 and best["delta_acc_vs_homogeneous"] > 0 and best["delta_acc_vs_shuffled"] > 0:
        lines.append(
            f"`{best['rule']}` is a plausible replacement candidate on this sweep, but it should be rerun with a larger independent validation budget before changing the paper rule."
        )
    else:
        lines.append(
            "Do not replace the current paper rule. The richer rules did not deliver a clear validation accuracy gain over the 4-feature sigmoid under these controls."
        )
    lines.extend(
        [
            "",
            "The extended gates remain useful as negative/robustness evidence: extra positional, interaction, gradient, L1-like, and two-gate degrees of freedom did not obviously buy a stronger paper claim at this budget.",
            "",
            f"Runtime: {results['runtime_seconds']:.2f} seconds.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--search-seed", type=int, default=20260524)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    overrides = {
        "validation_seeds": tuple(range(10)),
        "search_seeds": tuple(range(4)),
        "search_random_candidates": 24,
        "search_generations": 3,
        "search_population": 10,
        "search_test_trials": 80,
        "test_trials": 320,
    }
    budget = {"random_candidates": 24, "generations": 3, "population": 10}
    if args.quick:
        overrides.update(
            {
                "validation_seeds": tuple(range(4)),
                "search_seeds": tuple(range(2)),
                "search_random_candidates": 8,
                "search_generations": 1,
                "search_population": 6,
                "search_test_trials": 48,
                "test_trials": 120,
            }
        )
        budget = {"random_candidates": 8, "generations": 1, "population": 6}
    cfg = base.Config(**overrides)
    dev = base.make_development(cfg.n_neurons)
    search_bundles = base.make_bundles(cfg.search_seeds, cfg, dev, cfg.search_test_trials)
    val_bundles = base.make_bundles(cfg.validation_seeds, cfg, dev, cfg.test_trials)

    specs = [
        ("paper4_refit_control", "paper4", False, 0.0, 0.045),
        ("ext8_accuracy", "ext8", False, 0.0, 0.045),
        ("ext8_sparse_l1", "ext8", False, 0.012, 0.045),
        ("ext8_multiobj_sep", "ext8_plus_sinus", False, 0.003, 0.085),
        ("two_gate_ext8", "ext8", True, 0.006, 0.055),
    ]
    rules = []
    for i, (name, fkind, two_gate, l1, sep_w) in enumerate(specs):
        rules.append(
            search_rule(
                name,
                fkind,
                dev,
                search_bundles,
                cfg,
                args.search_seed + i * 101,
                two_gate,
                l1,
                sep_w,
                budget["random_candidates"],
                budget["generations"],
                budget["population"],
            )
        )

    per_seed, aggregate = per_seed_eval(rules, dev, val_bundles, cfg)
    summary_rows = []
    for rule in rules:
        agg = aggregate[rule["name"]]
        summary_rows.append(
            {
                "rule": rule["name"],
                "accuracy_mean": agg["readout_accuracy"]["mean"],
                "accuracy_std": agg["readout_accuracy"]["std"],
                "separation_mean": agg["prequery_class_separation"]["mean"],
                "delta_acc_vs_paper": agg["readout_accuracy"]["mean"] - aggregate["paper_rule"]["readout_accuracy"]["mean"],
                "delta_acc_vs_homogeneous": agg["readout_accuracy"]["mean"] - aggregate[f"{rule['name']}__homogeneous"]["readout_accuracy"]["mean"],
                "delta_acc_vs_shuffled": agg["readout_accuracy"]["mean"] - aggregate[f"{rule['name']}__shuffled"]["readout_accuracy"]["mean"],
                "delta_acc_vs_random_gate": agg["readout_accuracy"]["mean"] - aggregate[f"{rule['name']}__random_gate_field"]["readout_accuracy"]["mean"],
                "notes": f"{rule['feature_kind']}; {'two gates' if rule['two_gate'] else 'one gate'}; l1={rule['l1_coeff']}",
            }
        )
    results = {
        "description": "Phase 2 sweep for richer developmental plasticity gates.",
        "config": asdict(cfg),
        "paper_rule_weights": PAPER_WEIGHTS.tolist(),
        "search_budget": budget,
        "rules": rules,
        "aggregate": aggregate,
        "summary_rows": summary_rows,
        "per_seed": per_seed,
        "runtime_seconds": time.perf_counter() - start,
    }
    (OUT / "better_gate_search_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_csv(OUT / "better_gate_search_summary.csv", rules, aggregate)
    write_per_seed_csv(OUT / "better_gate_search_per_seed.csv", per_seed)
    write_results_md(OUT / "RESULTS.md", results)
    print(
        f"wrote outputs under {OUT}; best "
        f"{max(summary_rows, key=lambda r: r['accuracy_mean'])['rule']}; "
        f"runtime {results['runtime_seconds']:.2f}s"
    )


if __name__ == "__main__":
    main()
