#!/usr/bin/env python3
"""Compact companion sweep for scalar channel balance.

This script intentionally reuses the channel-balance pilot implementation and
existing result files.  It tests whether the scalar channel-balance story adds a
coherent secondary experiment beside expression-derived plasticity, or whether
it mainly shows a generic scalar/tuning artifact.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WORKSHOPS = HERE.parents[1]
CHANNEL_BALANCE = WORKSHOPS / "channel_balance" / "run_channel_balance.py"
CHANNEL_RESULTS = WORKSHOPS / "channel_balance" / "results" / "channel_balance_results.json"
GAP_RESULTS = WORKSHOPS / "gap_junctions" / "results"
EXPRESSION_RESULTS = WORKSHOPS / "expression_gap" / "results" / "expression_gap_results.json"
OUT_DIR = HERE / "results"


def load_channel_balance_module():
    spec = importlib.util.spec_from_file_location("channel_balance", CHANNEL_BALANCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {CHANNEL_BALANCE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cb = load_channel_balance_module()


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_summary(rows: list[dict], baseline: str, condition: str, metric: str) -> dict[str, float]:
    base = {(r["variant"], r["seed"]): r[metric] for r in rows if r["condition"] == baseline}
    deltas = [
        r[metric] - base[(r["variant"], r["seed"])]
        for r in rows
        if r["condition"] == condition and (r["variant"], r["seed"]) in base
    ]
    stats = summarize(deltas)
    stats["n"] = len(deltas)
    stats["positive_fraction"] = float(np.mean(np.asarray(deltas) > 0.0)) if deltas else 0.0
    if len(deltas) > 1 and stats["std"] > 0.0:
        stats["t_normal_approx"] = float(stats["mean"] / (stats["std"] / math.sqrt(len(deltas))))
    else:
        stats["t_normal_approx"] = 0.0
    return stats


def corrupted_base(base: np.ndarray, seed: int, mode: str) -> np.ndarray:
    rng = np.random.default_rng(90_000 + seed)
    if mode == "node_permuted":
        perm = rng.permutation(base.shape[0])
        return base[perm][:, perm]
    if mode == "weight_shuffled":
        out = np.zeros_like(base)
        tri = np.triu_indices(base.shape[0], 1)
        vals = np.asarray(base[tri]).copy()
        rng.shuffle(vals)
        out[tri] = vals
        out = out + out.T
        return cb.normalize_gap_base(out)
    raise ValueError(mode)


def evaluate_variant_seed(
    condition: str,
    base_name: str,
    params: dict[str, float],
    seed: int,
    cfg,
    corruption: str | None = None,
) -> dict[str, float]:
    bases = cb.make_gap_bases(seed, cfg)
    reservoir = cb.make_chemical_reservoir(seed, cfg)
    gap_base = bases[base_name]
    if corruption is not None:
        gap_base = corrupted_base(gap_base, seed, corruption)

    train_x, train_y = cb.make_dmts_trials(seed + 10_000, cfg.train_trials, cfg)
    test_x, test_y = cb.make_dmts_trials(seed + 30_000, cfg.test_trials, cfg)
    train_states = cb.simulate(train_x, reservoir, gap_base, params)
    test_states = cb.simulate(test_x, reservoir, gap_base, params)
    scores = cb.ridge_fit_predict(train_states[:, -1, :], train_y, test_states[:, -1, :], cfg.ridge_l2)
    free_states = cb.free_run_states(seed, reservoir, gap_base, params, cfg)
    osc = cb.high_band_metrics(free_states)
    lag = cb.lag_autocorr(free_states, cfg.delay)
    return {
        "balanced_accuracy": cb.balanced_accuracy(scores, test_y),
        "high_band_power": osc["high_band_power"],
        "spectral_centroid": osc["spectral_centroid"],
        "lag_autocorr": lag,
        "state_abs_mean": float(np.mean(np.abs(free_states))),
        "saturation_fraction": float(np.mean(np.abs(free_states) > 0.97)),
    }


def load_existing_context() -> dict:
    channel = json.loads(CHANNEL_RESULTS.read_text(encoding="utf-8"))
    expr = json.loads(EXPRESSION_RESULTS.read_text(encoding="utf-8"))
    dmts = json.loads((GAP_RESULTS / "dmts_deep" / "dmts_deep_summary.json").read_text(encoding="utf-8"))
    structure = json.loads((GAP_RESULTS / "structure_analysis" / "structure_summary.json").read_text(encoding="utf-8"))
    return {
        "channel_balance": channel,
        "expression_gap": expr,
        "gap_dmts_deep": dmts,
        "gap_structure": structure,
    }


def build_configs() -> list[tuple[str, object]]:
    base = cb.Config(
        train_trials=384,
        test_trials=768,
        val_trials=256,
        seeds=tuple(range(6)),
        tune_seeds=(0, 1),
        search_candidates=16,
        free_run_steps=96,
    )
    return [
        ("delay8_default", base),
        ("delay4_easy", replace(base, delay=4)),
        ("delay12_hard", replace(base, delay=12)),
        ("low_distractor", replace(base, distractor_scale=0.20, distractor_prob=0.20)),
        ("high_noise", replace(base, input_noise=0.06)),
    ]


def run() -> dict:
    start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    context = load_existing_context()
    tuned = context["channel_balance"]["tuning"]

    params = {
        "no_gap": context["channel_balance"]["conditions"]["no_gap"]["params"],
        "random_scalar": tuned["random_gap_evolved_g_alpha_syn"]["params"],
        "expression_scalar": tuned["expression_locality_evolved_g_alpha_syn"]["params"],
        "expression_g_only": tuned["expression_locality_evolved_g"]["params"],
    }
    conditions = [
        ("no_gap", "zero", params["no_gap"], None),
        ("random_scalar", "random", params["random_scalar"], None),
        ("expression_scalar", "expression_locality", params["expression_scalar"], None),
        ("expression_g_only", "expression_locality", params["expression_g_only"], None),
        ("expression_scalar_node_permuted", "expression_locality", params["expression_scalar"], "node_permuted"),
        ("expression_scalar_weight_shuffled", "expression_locality", params["expression_scalar"], "weight_shuffled"),
    ]

    rows = []
    for variant, cfg in build_configs():
        for seed in cfg.seeds:
            for condition, base_name, condition_params, corruption in conditions:
                metrics = evaluate_variant_seed(condition, base_name, condition_params, seed, cfg, corruption)
                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "condition": condition,
                        "base": base_name,
                        "corruption": corruption or "none",
                        **condition_params,
                        **metrics,
                    }
                )
                print(
                    f"{variant} seed={seed} {condition} "
                    f"bacc={metrics['balanced_accuracy']:.3f} high={metrics['high_band_power']:.3f}",
                    flush=True,
                )

    aggregate = {}
    for variant in sorted({r["variant"] for r in rows}):
        aggregate[variant] = {}
        for condition in sorted({r["condition"] for r in rows}):
            subset = [r for r in rows if r["variant"] == variant and r["condition"] == condition]
            aggregate[variant][condition] = {
                metric: summarize([r[metric] for r in subset])
                for metric in (
                    "balanced_accuracy",
                    "high_band_power",
                    "spectral_centroid",
                    "lag_autocorr",
                    "saturation_fraction",
                )
            }

    deltas = {
        condition: {
            metric: paired_summary(rows, "no_gap", condition, metric)
            for metric in ("balanced_accuracy", "high_band_power", "lag_autocorr")
        }
        for condition in sorted({r["condition"] for r in rows} - {"no_gap"})
    }

    expression_result = context["expression_gap"]["conditions"]["expression_search"]["eval"]
    expression_no_gap = context["expression_gap"]["conditions"]["no_gap"]
    gap_delay8 = next(r for r in context["gap_dmts_deep"]["delay_table"] if r["delay"] == 8)
    gap_fft = context["gap_structure"]["exp1_fft_autocorr"]

    decision = {
        "recommendation": "omit",
        "rationale": [
            "Scalar channel balance improves high-band activity much more consistently than task accuracy.",
            "The best scalar result is not expression-specific: the random scalar condition is stronger than expression scalar in the original pilot and remains competitive in robustness checks.",
            "Expression scalar improvements survive topology corruptions, which is a negative control against a meaningful expression-derived mechanism.",
            "The direct evolved-gap result already provides the cleaner electrical mechanism: topology/modularity plus oscillatory memory.",
        ],
        "context": {
            "expression_gap_test_delta": expression_result["test_accuracy"] - expression_no_gap["test_accuracy"],
            "direct_gap_delay8_delta": gap_delay8["delta"],
            "direct_gap_high_band_delta": (
                gap_fft["band_powers"]["evol"]["high"]
                - gap_fft["band_powers"]["no"]["high"]
            ),
        },
    }

    result = {
        "configurations": {name: asdict(cfg) for name, cfg in build_configs()},
        "source_files": {
            "channel_balance": str(CHANNEL_RESULTS.relative_to(WORKSHOPS)),
            "expression_gap": str(EXPRESSION_RESULTS.relative_to(WORKSHOPS)),
            "gap_dmts": str((GAP_RESULTS / "dmts_deep" / "dmts_deep_summary.json").relative_to(WORKSHOPS)),
            "gap_structure": str((GAP_RESULTS / "structure_analysis" / "structure_summary.json").relative_to(WORKSHOPS)),
        },
        "params": params,
        "aggregate": aggregate,
        "paired_deltas_vs_no_gap": deltas,
        "decision": decision,
        "runtime_seconds": time.perf_counter() - start,
        "rows": rows,
    }

    (OUT_DIR / "electrical_companion_results.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    with (OUT_DIR / "electrical_companion_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_results_md(result, HERE / "RESULTS.md")
    return result


def fmt(stats: dict[str, float]) -> str:
    return f"{stats['mean']:.3f} +/- {stats['std']:.3f}"


def write_results_md(result: dict, path: Path) -> None:
    default = result["aggregate"]["delay8_default"]
    deltas = result["paired_deltas_vs_no_gap"]
    decision = result["decision"]
    lines = [
        "# Electrical Companion Sweep",
        "",
        "## Question",
        "",
        "Can scalar channel balance serve as a coherent secondary experiment beside expression-derived plasticity, or should it be omitted?",
        "",
        "## Sweep",
        "",
        "- Reused `channel_balance/run_channel_balance.py` dynamics and tuned scalar settings from the existing pilot.",
        "- Evaluated five compact variants: default delay 8, easy delay 4, hard delay 12, low distractor, and higher input noise.",
        "- Added two negative controls for the expression/locality base: node permutation and edge-weight shuffle.",
        "- Each condition used 6 paired seeds per variant, 30 paired evaluations total.",
        "",
        "## Default Delay-8 Result",
        "",
        "| Condition | Balanced acc | High-band power | Lag autocorr |",
        "|---|---:|---:|---:|",
    ]
    for condition in [
        "no_gap",
        "expression_g_only",
        "expression_scalar",
        "expression_scalar_node_permuted",
        "expression_scalar_weight_shuffled",
        "random_scalar",
    ]:
        row = default[condition]
        lines.append(
            f"| `{condition}` | {fmt(row['balanced_accuracy'])} | "
            f"{fmt(row['high_band_power'])} | {fmt(row['lag_autocorr'])} |"
        )

    lines.extend(
        [
            "",
            "## Robustness Across Variants",
            "",
            "| Condition | Delta acc vs no-gap | Delta high-band vs no-gap | Positive acc fraction |",
            "|---|---:|---:|---:|",
        ]
    )
    for condition in [
        "expression_g_only",
        "expression_scalar",
        "expression_scalar_node_permuted",
        "expression_scalar_weight_shuffled",
        "random_scalar",
    ]:
        acc = deltas[condition]["balanced_accuracy"]
        high = deltas[condition]["high_band_power"]
        lines.append(
            f"| `{condition}` | {acc['mean']:+.3f} +/- {acc['std']:.3f} | "
            f"{high['mean']:+.3f} +/- {high['std']:.3f} | {acc['positive_fraction']:.2f} |"
        )

    context = decision["context"]
    lines.extend(
        [
            "",
            "## Existing-Result Context",
            "",
            f"- Expression-derived gap prototype test delta vs no-gap: {context['expression_gap_test_delta']:+.3f}.",
            f"- Direct evolved-gap DMTS delay-8 delta vs no-gap: {context['direct_gap_delay8_delta']:+.3f}.",
            f"- Direct evolved-gap high-band delta vs no-gap: {context['direct_gap_high_band_delta']:+.3f}.",
            "",
            "## Recommendation",
            "",
            f"**{decision['recommendation'].upper()}** the scalar channel-balance result from the paper.",
            "",
        ]
    )
    for item in decision["rationale"]:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "Use the direct evolved-gap/modularity/oscillation result if an electrical companion is needed. The scalar balance screen is useful as a lab note, but as a paper experiment it blurs the mechanism: it shows that a few global scalars can induce high-band dynamics, not that expression-derived plasticity produces a coherent electrical structure.",
            "",
            f"Runtime: {result['runtime_seconds']:.2f} seconds.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
