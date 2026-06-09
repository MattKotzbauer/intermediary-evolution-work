#!/usr/bin/env python3
"""Probe developmental/task alignment failures for compact plasticity gates."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEARCH_DIR = ROOT / "experiments" / "prototypes"
SEARCH_RESULTS = SEARCH_DIR / "results" / "plasticity_gate_search_results.json"
OUT_DIR = ROOT / "results" / "sweeps" / "phase2_task_variant_failures"
RESULTS_DIR = OUT_DIR / "results"

sys.path.insert(0, str(SEARCH_DIR))
import run_plasticity_gate_search as pg  # noqa: E402


FEATURE_NAMES = ("bias", "sample_morphogen", "distractor_morphogen", "sinusoidal_expression")
CONDITIONS = ("fixed_lead_gate", "re_searched_gate", "homogeneous_researched", "shuffled_researched", "no_plasticity")


@dataclass(frozen=True)
class VariantSpec:
    name: str
    category: str
    description: str
    dev_sample_center: float = -0.58
    dev_sample_width: float = 0.34
    dev_distractor_centers: tuple[float, ...] = (0.28,)
    dev_distractor_width: float = 0.38
    task_sample_center: float = -0.58
    task_sample_width: float = 0.34
    task_distractor_centers: tuple[float, ...] = (0.28,)
    task_distractor_width: float = 0.38
    randomize_centers_per_seed: bool = False


@dataclass(frozen=True)
class VariantBundle:
    seed: int
    dev: dict[str, np.ndarray]
    reservoir: dict[str, np.ndarray]
    train_inputs: np.ndarray
    train_labels: np.ndarray
    test_inputs: np.ndarray
    test_labels: np.ndarray


def gaussian(x: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-((x - center) / width) ** 2)


def composite_bands(x: np.ndarray, centers: tuple[float, ...], width: float) -> np.ndarray:
    bands = np.vstack([gaussian(x, center, width) for center in centers])
    return np.max(bands, axis=0)


def make_variant_dev(spec: VariantSpec, n: int, seed: int | None = None) -> dict[str, np.ndarray]:
    x = np.linspace(-1.0, 1.0, n)
    if spec.randomize_centers_per_seed:
        rng = np.random.default_rng(90_000 + int(seed or 0))
        sample_center = float(rng.uniform(-0.82, 0.20))
        distractor_center = float(rng.uniform(-0.10, 0.82))
        if abs(sample_center - distractor_center) < 0.28:
            distractor_center = float(np.clip(distractor_center + 0.36, -0.82, 0.82))
        dev_distractors = (distractor_center,)
        task_distractors = (distractor_center,)
    else:
        sample_center = spec.dev_sample_center
        dev_distractors = spec.dev_distractor_centers
        task_distractors = spec.task_distractor_centers

    sample = gaussian(x, sample_center, spec.dev_sample_width)
    distractor = composite_bands(x, dev_distractors, spec.dev_distractor_width)
    task_sample = gaussian(
        x,
        sample_center if spec.randomize_centers_per_seed else spec.task_sample_center,
        spec.task_sample_width,
    )
    task_distractor = composite_bands(x, task_distractors, spec.task_distractor_width)
    sinusoidal = np.sin(2.5 * math.pi * (x + 1.0))
    features = np.column_stack([np.ones(n), sample, distractor, sinusoidal])
    return {
        "position": x,
        "sample_morphogen": sample,
        "distractor_morphogen": distractor,
        "sinusoidal_expression": sinusoidal,
        "features": features,
        "task_sample_band": task_sample,
        "task_distractor_band": task_distractor,
        "sample_center": float(sample_center if spec.randomize_centers_per_seed else spec.dev_sample_center),
        "distractor_centers": [float(v) for v in dev_distractors],
        "task_sample_center": float(sample_center if spec.randomize_centers_per_seed else spec.task_sample_center),
        "task_distractor_centers": [float(v) for v in task_distractors],
    }


def make_variant_reservoir(seed: int, cfg: pg.Config, dev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 10_000)
    n = cfg.n_neurons
    k = cfg.n_classes
    x = dev["position"]
    sample = dev["task_sample_band"]
    distractor = dev["task_distractor_band"]

    distance = np.abs(x[:, None] - x[None, :])
    local_mask = np.exp(-(distance / 0.48) ** 2)
    w_rec = rng.normal(0.0, 1.0, size=(n, n)) * local_mask
    np.fill_diagonal(w_rec, 0.0)
    w_rec *= cfg.recurrent_radius / max(pg.spectral_radius(w_rec), 1e-9)

    n_inputs = 2 * k + 1
    w_in = rng.normal(0.0, 0.16, size=(n, n_inputs))
    class_vectors = rng.normal(0.0, 1.0, size=(k, n))
    distractor_vectors = rng.normal(0.0, 1.0, size=(k, n))
    class_vectors /= np.linalg.norm(class_vectors, axis=1, keepdims=True) + 1e-9
    distractor_vectors /= np.linalg.norm(distractor_vectors, axis=1, keepdims=True) + 1e-9
    for cls in range(k):
        w_in[:, cls] += cfg.input_scale * sample * class_vectors[cls] * math.sqrt(n)
        w_in[:, k + cls] += cfg.distractor_scale * distractor * distractor_vectors[cls] * math.sqrt(n)
    w_in[:, -1] += cfg.query_scale * rng.normal(0.0, 1.0, size=n)
    bias = 0.025 * rng.normal(0.0, 1.0, size=n)
    return {"w_rec": w_rec, "w_in": w_in, "bias": bias}


def make_variant_bundles(
    spec: VariantSpec,
    seeds: tuple[int, ...],
    cfg: pg.Config,
    test_trials: int,
) -> list[VariantBundle]:
    bundle_cfg = replace(cfg, test_trials=test_trials)
    bundles = []
    for seed in seeds:
        dev = make_variant_dev(spec, bundle_cfg.n_neurons, seed)
        train_inputs, train_labels = pg.make_trials(seed + 30_000, bundle_cfg.train_trials, bundle_cfg)
        test_inputs, test_labels = pg.make_trials(seed + 40_000, bundle_cfg.test_trials, bundle_cfg)
        bundles.append(
            VariantBundle(
                seed=seed,
                dev=dev,
                reservoir=make_variant_reservoir(seed, bundle_cfg, dev),
                train_inputs=train_inputs,
                train_labels=train_labels,
                test_inputs=test_inputs,
                test_labels=test_labels,
            )
        )
    return bundles


def load_lead_weights() -> np.ndarray:
    if SEARCH_RESULTS.exists():
        data = json.loads(SEARCH_RESULTS.read_text(encoding="utf-8"))
        return np.asarray(data["search"]["best_weights"], dtype=np.float64)
    return pg.HAND_SET_WEIGHTS.copy()


def variant_matrix() -> list[VariantSpec]:
    return [
        VariantSpec("baseline_aligned", "positive_control", "Canonical aligned sample and distractor bands."),
        VariantSpec(
            "sample_band_shifted",
            "moved_band",
            "Task sample band is moved toward the midline while developmental features remain canonical.",
            task_sample_center=-0.08,
        ),
        VariantSpec(
            "distractor_band_shifted_left",
            "moved_band",
            "Task distractor band is moved onto the canonical sample side.",
            task_distractor_centers=(-0.52,),
        ),
        VariantSpec(
            "task_bands_swapped",
            "swapped",
            "Task sample and distractor bands are swapped relative to canonical developmental features.",
            task_sample_center=0.28,
            task_distractor_centers=(-0.58,),
        ),
        VariantSpec(
            "overlapping_bands",
            "overlap",
            "Developmental and task sample/distractor bands strongly overlap.",
            dev_sample_center=-0.16,
            dev_distractor_centers=(-0.04,),
            task_sample_center=-0.16,
            task_distractor_centers=(-0.04,),
            dev_sample_width=0.42,
            dev_distractor_width=0.42,
            task_sample_width=0.42,
            task_distractor_width=0.42,
        ),
        VariantSpec(
            "two_extra_distractor_bands",
            "multi_distractor",
            "Three distractor bands are present, including one near the sample band.",
            dev_distractor_centers=(-0.76, 0.04, 0.58),
            task_distractor_centers=(-0.76, 0.04, 0.58),
            dev_distractor_width=0.25,
            task_distractor_width=0.25,
        ),
        VariantSpec(
            "per_seed_random_centers",
            "randomized_centers",
            "Sample and distractor centers are redrawn for each task seed.",
            randomize_centers_per_seed=True,
        ),
    ]


def gate_summary_for_bundles(weights: np.ndarray, bundles: list[VariantBundle]) -> dict[str, float]:
    rows = []
    for bundle in bundles:
        gates = pg.gates_from_weights(bundle.dev["features"], weights)
        rows.append(
            {
                "gate_mean": float(np.mean(gates)),
                "gate_std": float(np.std(gates)),
                "corr_dev_sample": float(np.corrcoef(gates, bundle.dev["sample_morphogen"])[0, 1]),
                "corr_dev_distractor": float(np.corrcoef(gates, bundle.dev["distractor_morphogen"])[0, 1]),
                "corr_task_sample": float(np.corrcoef(gates, bundle.dev["task_sample_band"])[0, 1]),
                "corr_task_distractor": float(np.corrcoef(gates, bundle.dev["task_distractor_band"])[0, 1]),
            }
        )
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def evaluate_gates(weights: np.ndarray, bundles: list[VariantBundle], cfg: pg.Config, include_dynamics: bool) -> dict[str, float]:
    accuracies = []
    separations = []
    retentions = []
    energies = []
    for bundle in bundles:
        gates = pg.gates_from_weights(bundle.dev["features"], weights)
        train = pg.simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
        test = pg.simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
        accuracies.append(pg.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg))
        if include_dynamics:
            separations.append(pg.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes))
            retentions.append(pg.cosine_retention(test["early_state"], test["prequery_state"]))
            energies.append(float(test["fast_energy"][-1]))
    out = {
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0,
    }
    if include_dynamics:
        out.update(
            {
                "separation_mean": float(np.mean(separations)),
                "retention_mean": float(np.mean(retentions)),
                "fast_energy_mean": float(np.mean(energies)),
            }
        )
    return out


def search_fitness(weights: np.ndarray, bundles: list[VariantBundle], cfg: pg.Config) -> float:
    metrics = evaluate_gates(weights, bundles, cfg, include_dynamics=True)
    gates = [pg.gates_from_weights(bundle.dev["features"], weights) for bundle in bundles]
    means = np.asarray([np.mean(g) for g in gates])
    stds = np.asarray([np.std(g) for g in gates])
    boundary_penalty = float(np.mean(np.maximum(0.0, 0.08 - means) + np.maximum(0.0, means - 0.82)))
    variance_penalty = float(np.mean(np.maximum(0.0, 0.12 - stds)))
    weight_penalty = 0.0005 * float(np.mean(np.square(weights)))
    return (
        metrics["accuracy_mean"]
        + 0.045 * math.tanh(metrics["separation_mean"] / 2.0)
        + 0.010 * metrics["retention_mean"]
        - 0.30 * boundary_penalty
        - 0.35 * variance_penalty
        - weight_penalty
    )


def run_variant_search(
    bundles: list[VariantBundle],
    cfg: pg.Config,
    seed: int,
    random_candidates: int,
    generations: int,
    population: int,
) -> dict:
    rng = np.random.default_rng(seed)
    best_weights = pg.HAND_SET_WEIGHTS.copy()
    best_fitness = search_fitness(best_weights, bundles, cfg)
    trace = [{"stage": "init_hand_set", "eval": 0, "fitness": best_fitness, "weights": best_weights.tolist()}]
    candidates = [np.zeros(4), pg.HAND_SET_WEIGHTS.copy(), np.array([-1.0, 3.5, -3.5, 0.0])]
    while len(candidates) < random_candidates:
        candidates.append(rng.normal(0.0, cfg.initial_sigma, size=4))

    scored = []
    eval_count = 0
    for candidate in candidates:
        fitness = search_fitness(candidate, bundles, cfg)
        eval_count += 1
        scored.append((fitness, candidate.copy()))
        if fitness > best_fitness:
            best_fitness = fitness
            best_weights = candidate.copy()
    scored.sort(key=lambda item: item[0], reverse=True)
    trace.append({"stage": "random", "eval": eval_count, "fitness": best_fitness, "weights": best_weights.tolist()})

    elite_n = max(2, int(round(population * cfg.elite_fraction)))
    mean = np.mean([w for _, w in scored[:elite_n]], axis=0)
    sigma = np.full(4, cfg.initial_sigma * 0.75)
    for generation in range(generations):
        gen_scored = []
        population_weights = rng.normal(mean, sigma, size=(population, 4))
        population_weights[0] = best_weights
        for candidate in population_weights:
            candidate = np.clip(candidate, -8.0, 8.0)
            fitness = search_fitness(candidate, bundles, cfg)
            eval_count += 1
            gen_scored.append((fitness, candidate.copy()))
            if fitness > best_fitness:
                best_fitness = fitness
                best_weights = candidate.copy()
        gen_scored.sort(key=lambda item: item[0], reverse=True)
        elites = np.asarray([w for _, w in gen_scored[:elite_n]])
        mean = 0.70 * np.mean(elites, axis=0) + 0.30 * best_weights
        sigma = np.maximum(0.20, 0.65 * sigma + 0.35 * np.std(elites, axis=0))
        trace.append(
            {
                "stage": f"es_generation_{generation + 1}",
                "eval": eval_count,
                "fitness": best_fitness,
                "weights": best_weights.tolist(),
                "sigma": sigma.tolist(),
            }
        )
    return {
        "search_seed": seed,
        "evaluations": eval_count,
        "best_fitness": float(best_fitness),
        "best_weights": best_weights.tolist(),
        "trace": trace,
    }


def evaluate_variant_conditions(
    lead_weights: np.ndarray,
    searched_weights: np.ndarray,
    bundles: list[VariantBundle],
    cfg: pg.Config,
) -> tuple[list[dict], dict]:
    per_seed = []
    for bundle in bundles:
        searched = pg.gates_from_weights(bundle.dev["features"], searched_weights)
        condition_gates = {
            "fixed_lead_gate": pg.gates_from_weights(bundle.dev["features"], lead_weights),
            "re_searched_gate": searched,
            "homogeneous_researched": np.full_like(searched, float(np.mean(searched))),
            "shuffled_researched": searched.copy(),
            "no_plasticity": np.zeros_like(searched),
        }
        rng = np.random.default_rng(bundle.seed + 20_000)
        rng.shuffle(condition_gates["shuffled_researched"])
        row = {
            "seed": bundle.seed,
            "dev_centers": {
                "sample": bundle.dev["sample_center"],
                "distractors": bundle.dev["distractor_centers"],
                "task_sample": bundle.dev["task_sample_center"],
                "task_distractors": bundle.dev["task_distractor_centers"],
            },
            "conditions": {},
        }
        for condition, gates in condition_gates.items():
            train = pg.simulate(bundle.train_inputs, bundle.reservoir, gates, cfg)
            test = pg.simulate(bundle.test_inputs, bundle.reservoir, gates, cfg)
            row["conditions"][condition] = {
                "readout_accuracy": pg.readout_accuracy(train, bundle.train_labels, test, bundle.test_labels, cfg),
                "prequery_class_separation": pg.class_separation(test["prequery_state"], bundle.test_labels, cfg.n_classes),
                "cue_to_prequery_cosine_retention": pg.cosine_retention(test["early_state"], test["prequery_state"]),
                "final_fast_weight_energy": float(test["fast_energy"][-1]),
                "gate_mean": float(np.mean(gates)),
                "gate_std": float(np.std(gates)),
            }
        per_seed.append(row)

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
            aggregate[condition][metric] = pg.summarize([row["conditions"][condition][metric] for row in per_seed])
    return per_seed, aggregate


def classify_variant(aggregate: dict, fixed_summary: dict, searched_summary: dict) -> tuple[str, str]:
    fixed_acc = aggregate["fixed_lead_gate"]["readout_accuracy"]["mean"]
    searched_acc = aggregate["re_searched_gate"]["readout_accuracy"]["mean"]
    hom_acc = aggregate["homogeneous_researched"]["readout_accuracy"]["mean"]
    shuf_acc = aggregate["shuffled_researched"]["readout_accuracy"]["mean"]
    best_control = max(hom_acc, shuf_acc)
    fixed_transfer = fixed_acc - best_control
    searched_adv = searched_acc - best_control
    sign_ok = searched_summary["corr_task_sample"] > 0.25 and searched_summary["corr_task_distractor"] < -0.25
    if max(fixed_acc, searched_acc) >= 0.95 and best_control >= 0.95 and max(fixed_transfer, searched_adv) < 0.03:
        return "saturated_no_identifiable_advantage", "All plastic conditions are near ceiling, so this is not an informative failure of the gate."
    if fixed_transfer >= 0.04 and searched_adv >= 0.04 and sign_ok:
        return "robust_transfer_and_recovery", "Fixed gate transfers and re-search recovers positive sample/negative distractor placement."
    if fixed_transfer < 0.0 and searched_adv >= 0.04 and sign_ok:
        return "fixed_fails_search_recovers", "Fixed gate fails against controls, but re-search recovers useful sign/placement."
    if searched_adv >= 0.04 and not sign_ok:
        return "behavior_recovers_not_expected_sign", "Re-search improves behavior, but the learned field is not cleanly positive-sample/negative-distractor."
    if searched_adv < 0.025 and fixed_transfer < 0.025:
        return "boundary_or_failure", "Neither fixed transfer nor re-search produces a clear heterogeneous advantage."
    return "mixed_or_modest", "Effects are positive but below the clear-advantage threshold or inconsistent by sign."


def evaluate_variant(
    spec: VariantSpec,
    lead_weights: np.ndarray,
    cfg: pg.Config,
    args: argparse.Namespace,
    variant_index: int,
) -> dict:
    search_bundles = make_variant_bundles(spec, cfg.search_seeds, cfg, cfg.search_test_trials)
    search = run_variant_search(
        search_bundles,
        cfg,
        args.search_seed + 101 * variant_index,
        args.search_random_candidates,
        args.search_generations,
        args.search_population,
    )
    searched_weights = np.asarray(search["best_weights"], dtype=np.float64)
    validation_bundles = make_variant_bundles(spec, cfg.validation_seeds, cfg, cfg.test_trials)
    per_seed, aggregate = evaluate_variant_conditions(lead_weights, searched_weights, validation_bundles, cfg)
    fixed_summary = gate_summary_for_bundles(lead_weights, validation_bundles)
    searched_summary = gate_summary_for_bundles(searched_weights, validation_bundles)
    category, interpretation = classify_variant(aggregate, fixed_summary, searched_summary)
    acc = {condition: aggregate[condition]["readout_accuracy"]["mean"] for condition in CONDITIONS}
    best_control = max(acc["homogeneous_researched"], acc["shuffled_researched"])
    return {
        "name": spec.name,
        "category": spec.category,
        "description": spec.description,
        "spec": asdict(spec),
        "classification": category,
        "interpretation": interpretation,
        "search": search,
        "fixed_lead_weights": lead_weights.tolist(),
        "re_searched_weights": searched_weights.tolist(),
        "fixed_gate_summary": fixed_summary,
        "re_searched_gate_summary": searched_summary,
        "paired_accuracy_deltas": {
            "fixed_minus_best_researched_control": float(acc["fixed_lead_gate"] - best_control),
            "re_searched_minus_best_control": float(acc["re_searched_gate"] - best_control),
            "re_searched_minus_fixed": float(acc["re_searched_gate"] - acc["fixed_lead_gate"]),
            "re_searched_minus_homogeneous": float(acc["re_searched_gate"] - acc["homogeneous_researched"]),
            "re_searched_minus_shuffled": float(acc["re_searched_gate"] - acc["shuffled_researched"]),
        },
        "aggregate": aggregate,
        "per_seed": per_seed,
    }


def write_csvs(results: dict) -> None:
    summary_path = RESULTS_DIR / "variant_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "variant",
                "category",
                "classification",
                "fixed_acc",
                "re_searched_acc",
                "homogeneous_acc",
                "shuffled_acc",
                "no_plasticity_acc",
                "fixed_delta_vs_best_control",
                "re_searched_delta_vs_best_control",
                "re_searched_minus_fixed",
                "fixed_corr_task_sample",
                "fixed_corr_task_distractor",
                "searched_corr_task_sample",
                "searched_corr_task_distractor",
                "searched_w_bias",
                "searched_w_sample",
                "searched_w_distractor",
                "searched_w_sinusoid",
            ],
        )
        writer.writeheader()
        for variant in results["variants"]:
            agg = variant["aggregate"]
            deltas = variant["paired_accuracy_deltas"]
            fixed = variant["fixed_gate_summary"]
            searched = variant["re_searched_gate_summary"]
            weights = variant["re_searched_weights"]
            writer.writerow(
                {
                    "variant": variant["name"],
                    "category": variant["category"],
                    "classification": variant["classification"],
                    "fixed_acc": agg["fixed_lead_gate"]["readout_accuracy"]["mean"],
                    "re_searched_acc": agg["re_searched_gate"]["readout_accuracy"]["mean"],
                    "homogeneous_acc": agg["homogeneous_researched"]["readout_accuracy"]["mean"],
                    "shuffled_acc": agg["shuffled_researched"]["readout_accuracy"]["mean"],
                    "no_plasticity_acc": agg["no_plasticity"]["readout_accuracy"]["mean"],
                    "fixed_delta_vs_best_control": deltas["fixed_minus_best_researched_control"],
                    "re_searched_delta_vs_best_control": deltas["re_searched_minus_best_control"],
                    "re_searched_minus_fixed": deltas["re_searched_minus_fixed"],
                    "fixed_corr_task_sample": fixed["corr_task_sample"],
                    "fixed_corr_task_distractor": fixed["corr_task_distractor"],
                    "searched_corr_task_sample": searched["corr_task_sample"],
                    "searched_corr_task_distractor": searched["corr_task_distractor"],
                    "searched_w_bias": weights[0],
                    "searched_w_sample": weights[1],
                    "searched_w_distractor": weights[2],
                    "searched_w_sinusoid": weights[3],
                }
            )

    condition_path = RESULTS_DIR / "condition_metrics.csv"
    with condition_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "variant",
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
        for variant in results["variants"]:
            for condition in CONDITIONS:
                metrics = variant["aggregate"][condition]
                writer.writerow(
                    {
                        "variant": variant["name"],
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


def write_markdown(results: dict) -> None:
    lines = [
        "# Phase 2 Task Variant Failure Sweep",
        "",
        "Purpose: stress the compact four-gene developmental plasticity gate by changing the relationship between developmental morphogen features and the actual sample/distractor input bands. Each variant evaluates the fixed lead gate and a fresh four-gene re-search under the same variant.",
        "",
        "## Setup",
        "",
        f"- Feature rule: `{', '.join(FEATURE_NAMES)}`.",
        f"- Fixed lead weights: `{[round(x, 4) for x in results['lead_weights']]}`.",
        f"- Variants: {len(results['variants'])}; validation seeds per variant: {results['validation_seed_count']}; test trials per seed: {results['test_trials_per_seed']}.",
        f"- Re-search budget per variant: {results['search_random_candidates']} random candidates, {results['search_generations']} ES generations, population {results['search_population']}.",
        "",
        "## Summary",
        "",
        "| Variant | Fixed acc | Re-search acc | Best control | Fixed delta | Re-search delta | Search sample corr | Search distractor corr | Classification |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for variant in results["variants"]:
        agg = variant["aggregate"]
        best_control = max(
            agg["homogeneous_researched"]["readout_accuracy"]["mean"],
            agg["shuffled_researched"]["readout_accuracy"]["mean"],
        )
        deltas = variant["paired_accuracy_deltas"]
        searched = variant["re_searched_gate_summary"]
        lines.append(
            f"| `{variant['name']}` | "
            f"{agg['fixed_lead_gate']['readout_accuracy']['mean']:.3f} | "
            f"{agg['re_searched_gate']['readout_accuracy']['mean']:.3f} | "
            f"{best_control:.3f} | "
            f"{deltas['fixed_minus_best_researched_control']:+.3f} | "
            f"{deltas['re_searched_minus_best_control']:+.3f} | "
            f"{searched['corr_task_sample']:.3f} | "
            f"{searched['corr_task_distractor']:.3f} | "
            f"{variant['classification']} |"
        )

    lines.extend(["", "## Boundary Conditions", ""])
    for variant in results["variants"]:
        lines.append(f"- `{variant['name']}`: {variant['interpretation']}")

    saturated = [v for v in results["variants"] if v["classification"] == "saturated_no_identifiable_advantage"]
    failures = [v for v in results["variants"] if v["classification"] == "boundary_or_failure"]
    recoveries = [v for v in results["variants"] if v["classification"] == "fixed_fails_search_recovers"]
    sign_misses = [v for v in results["variants"] if v["classification"] == "behavior_recovers_not_expected_sign"]
    lines.extend(
        [
            "",
            "## Reviewer-Facing Limits",
            "",
            "- Fixed lead-gate transfer is not invariant to developmental/task misalignment; swapped or moved task bands can erase or reverse the advantage.",
            "- Re-search is the stricter test: when developmental features still identify the task-relevant bands, the recovered rule should be positive on sample and negative on distractor.",
            "- Overlap and multi-distractor variants are boundary cases because the four-gene rule has only one distractor feature and may not express a clean spatial mask for all distractors.",
            f"- Saturated/non-informative variants: {', '.join(f'`{v['name']}`' for v in saturated) if saturated else 'none.'}",
            f"- Clear boundary/failure variants: {', '.join(f'`{v['name']}`' for v in failures) if failures else 'none under this budget.'}",
            f"- Fixed-fails/search-recovers variants: {', '.join(f'`{v['name']}`' for v in recoveries) if recoveries else 'none under this budget.'}",
            f"- Behavioral recovery without expected sign: {', '.join(f'`{v['name']}`' for v in sign_misses) if sign_misses else 'none under this budget.'}",
            "",
            "## Files",
            "",
            "- `results/task_variant_failure_results.json`: full raw JSON, including per-seed metrics and search traces.",
            "- `results/variant_summary.csv`: one row per variant with fixed/re-searched deltas and learned sign/placement.",
            "- `results/condition_metrics.csv`: one row per variant/condition aggregate.",
            "",
            f"Runtime: {results['runtime_seconds']:.2f} seconds.",
        ]
    )
    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-seeds", type=int, default=5)
    parser.add_argument("--search-seeds", type=int, default=3)
    parser.add_argument("--test-trials", type=int, default=320)
    parser.add_argument("--search-test-trials", type=int, default=96)
    parser.add_argument("--search-random-candidates", type=int, default=28)
    parser.add_argument("--search-generations", type=int, default=3)
    parser.add_argument("--search-population", type=int, default=10)
    parser.add_argument("--search-seed", type=int, default=20260524)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.validation_seeds = 3
        args.search_seeds = 2
        args.test_trials = 160
        args.search_test_trials = 64
        args.search_random_candidates = 12
        args.search_generations = 1
        args.search_population = 8

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = replace(
        pg.Config(),
        validation_seeds=tuple(range(args.validation_seeds)),
        search_seeds=tuple(range(args.search_seeds)),
        test_trials=args.test_trials,
        search_test_trials=args.search_test_trials,
        search_random_candidates=args.search_random_candidates,
        search_generations=args.search_generations,
        search_population=args.search_population,
    )
    lead_weights = load_lead_weights()
    start = time.perf_counter()
    variants = []
    for i, spec in enumerate(variant_matrix()):
        print(f"running {spec.name} ...", flush=True)
        variants.append(evaluate_variant(spec, lead_weights, cfg, args, i))

    elapsed = time.perf_counter() - start
    results = {
        "runtime_seconds": elapsed,
        "feature_names": list(FEATURE_NAMES),
        "conditions": list(CONDITIONS),
        "lead_weights": lead_weights.tolist(),
        "config": asdict(cfg),
        "validation_seed_count": args.validation_seeds,
        "search_seed_count": args.search_seeds,
        "test_trials_per_seed": args.test_trials,
        "search_test_trials_per_seed": args.search_test_trials,
        "search_random_candidates": args.search_random_candidates,
        "search_generations": args.search_generations,
        "search_population": args.search_population,
        "variants": variants,
    }
    (RESULTS_DIR / "task_variant_failure_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    write_csvs(results)
    write_markdown(results)
    print(
        f"wrote {RESULTS_DIR / 'task_variant_failure_results.json'} and {OUT_DIR / 'RESULTS.md'}; "
        f"runtime {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
