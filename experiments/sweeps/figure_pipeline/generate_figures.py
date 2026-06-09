#!/usr/bin/env python3
"""Build publication figures from available experiment result JSON files."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
WORKSHOP_ROOT = HERE.parents[1]
OUTPUT_DIR = HERE / "figures"

DEV_RESULTS = WORKSHOP_ROOT / "dev_plasticity" / "results" / "dev_plasticity_results.json"
DEV_STRESS = WORKSHOP_ROOT / "dev_plasticity" / "results" / "dev_plasticity_stress.json"
GATE_SEARCH = (
    WORKSHOP_ROOT
    / "plasticity_gate_search"
    / "results"
    / "plasticity_gate_search_results.json"
)
DIFFICULTY_SWEEP_DIR = WORKSHOP_ROOT / "paper_sweeps" / "difficulty_sweep" / "results"
MECHANISM_ABLATION = (
    WORKSHOP_ROOT
    / "paper_sweeps"
    / "mechanism_ablation"
    / "mechanism_ablation_results.json"
)

FEATURE_NAMES = (
    "bias",
    "sample_morphogen",
    "distractor_morphogen",
    "sinusoidal_expression",
)
HAND_SET_WEIGHTS = np.asarray([-1.55, 4.35, -3.10, 0.45], dtype=float)

PALETTE = {
    "searched_heterogeneous": "#006d77",
    "hand_set_heterogeneous": "#83a833",
    "heterogeneous_dev": "#2a9d8f",
    "homogeneous_mean": "#6d6875",
    "shuffled_searched": "#d7822e",
    "shuffled_dev": "#d7822e",
    "random_gate_field": "#b56576",
    "random_expression_field": "#8a5a44",
    "no_plasticity": "#444444",
    "no_plastic": "#444444",
    "full_dev_gate": "#006d77",
    "trace_only": "#83a833",
    "fast_matrix_only": "#d7822e",
    "homogeneous_mean_both": "#6d6875",
    "inverted_both_gates": "#b56576",
    "position_shifted_gates": "#8a5a44",
}

LABELS = {
    "searched_heterogeneous": "Searched\nheterogeneous",
    "hand_set_heterogeneous": "Hand-set\nheterogeneous",
    "heterogeneous_dev": "Heterogeneous\ndevelopment",
    "homogeneous_mean": "Homogeneous\nmean gate",
    "shuffled_searched": "Shuffled\nsearched",
    "shuffled_dev": "Shuffled\ndevelopment",
    "random_gate_field": "Random\ngate field",
    "random_expression_field": "Random\nexpression",
    "no_plasticity": "No\nplasticity",
    "no_plastic": "No\nplasticity",
    "full_dev_gate": "Full dev\ngate",
    "trace_only": "Trace\nonly",
    "fast_matrix_only": "Fast matrix\nonly",
    "homogeneous_mean_both": "Homogeneous\nboth",
    "inverted_both_gates": "Inverted\nboth",
    "position_shifted_gates": "Position\nshifted",
}


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def metric(data: dict[str, Any], condition: str, name: str) -> tuple[float, float]:
    row = data["aggregate"][condition][name]
    return float(row["mean"]), float(row.get("std", 0.0))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def make_development(n: int = 256) -> dict[str, np.ndarray]:
    x = np.linspace(-1.0, 1.0, n)
    sample = np.exp(-((x + 0.58) / 0.34) ** 2)
    distractor = np.exp(-((x - 0.28) / 0.38) ** 2)
    sinusoidal = np.sin(2.5 * math.pi * (x + 1.0))
    features = np.column_stack([np.ones(n), sample, distractor, sinusoidal])
    return {
        "position": x,
        "sample_morphogen": sample,
        "distractor_morphogen": distractor,
        "sinusoidal_expression": sinusoidal,
        "features": features,
    }


def gates_from_weights(features: np.ndarray, weights: list[float] | np.ndarray) -> np.ndarray:
    return sigmoid(features @ np.asarray(weights, dtype=float))


def style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 400,
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.color": "#d8d8d8",
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: mpl.figure.Figure, stem: str, made: list[str]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = OUTPUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight")
        made.append(str(out.relative_to(HERE)))
    plt.close(fig)


def plot_gate_profile(search_data: dict[str, Any] | None, made: list[str]) -> None:
    dev = make_development()
    x = dev["position"]
    hand = gates_from_weights(dev["features"], HAND_SET_WEIGHTS)
    searched_weights = (
        search_data.get("search", {}).get("best_weights") if search_data else None
    )
    searched = gates_from_weights(dev["features"], searched_weights) if searched_weights else None

    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ax.fill_between(
        x,
        0,
        dev["sample_morphogen"],
        color="#b9d7ea",
        alpha=0.45,
        linewidth=0,
        label="Sample morphogen",
    )
    ax.fill_between(
        x,
        0,
        dev["distractor_morphogen"],
        color="#f1c27d",
        alpha=0.38,
        linewidth=0,
        label="Distractor morphogen",
    )
    ax.plot(x, hand, color=PALETTE["hand_set_heterogeneous"], lw=2.2, label="Hand-set gate")
    if searched is not None:
        ax.plot(
            x,
            searched,
            color=PALETTE["searched_heterogeneous"],
            lw=2.4,
            label="Searched gate",
        )
    ax.plot(
        x,
        0.5 + 0.18 * dev["sinusoidal_expression"],
        color="#7a7a7a",
        lw=1.1,
        ls=":",
        label="Sinusoidal expression",
    )
    ax.set(xlabel="Neuron position", ylabel="Expression / gate value", ylim=(-0.02, 1.04))
    ax.set_title("Developmental gate expression profile")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="y")
    save_figure(fig, "gate_expression_profile", made)


def bar_panel(
    ax: mpl.axes.Axes,
    data: dict[str, Any],
    conditions: list[str],
    metric_name: str,
    ylabel: str,
    percent: bool = False,
) -> None:
    vals = [metric(data, c, metric_name)[0] for c in conditions]
    errs = [metric(data, c, metric_name)[1] for c in conditions]
    if percent:
        vals = [100.0 * v for v in vals]
        errs = [100.0 * e for e in errs]
    xs = np.arange(len(conditions))
    ax.bar(
        xs,
        vals,
        yerr=errs,
        color=[PALETTE.get(c, "#777777") for c in conditions],
        edgecolor="#222222",
        linewidth=0.45,
        capsize=2.5,
    )
    ax.set_xticks(xs)
    ax.set_xticklabels([LABELS.get(c, c) for c in conditions])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    ax.margins(x=0.02)


def plot_accuracy_bars(
    search_data: dict[str, Any] | None,
    stress_data: dict[str, Any] | None,
    made: list[str],
) -> None:
    if search_data is not None:
        data = search_data
        conditions = [
            "searched_heterogeneous",
            "hand_set_heterogeneous",
            "homogeneous_mean",
            "shuffled_searched",
            "random_gate_field",
            "no_plasticity",
        ]
        title = "Delayed cue accuracy under stress setting"
    elif stress_data is not None:
        data = stress_data
        conditions = ["heterogeneous_dev", "homogeneous_mean", "shuffled_dev", "no_plastic"]
        title = "Delayed cue accuracy under stress setting"
    else:
        return

    conditions = [c for c in conditions if c in data["aggregate"]]
    fig, ax = plt.subplots(figsize=(5.7, 3.25))
    bar_panel(ax, data, conditions, "readout_accuracy", "Readout accuracy (%)", percent=True)
    ax.set_ylim(0, 105)
    ax.set_title(title)
    save_figure(fig, "main_accuracy_bars", made)


def plot_mechanism_bars(
    mechanism_data: dict[str, Any] | None,
    search_data: dict[str, Any] | None,
    stress_data: dict[str, Any] | None,
    made: list[str],
) -> None:
    if mechanism_data is not None:
        data = mechanism_data
        conditions = [
            "full_dev_gate",
            "trace_only",
            "fast_matrix_only",
            "homogeneous_mean_both",
            "inverted_both_gates",
            "position_shifted_gates",
            "no_plasticity",
        ]
        title_suffix = "mechanism ablation"
    elif search_data is not None:
        data = search_data
        conditions = [
            "searched_heterogeneous",
            "hand_set_heterogeneous",
            "homogeneous_mean",
            "shuffled_searched",
            "random_gate_field",
            "no_plasticity",
        ]
        title_suffix = "gate-field ablation"
    elif stress_data is not None:
        data = stress_data
        conditions = ["heterogeneous_dev", "homogeneous_mean", "shuffled_dev", "no_plastic"]
        title_suffix = "developmental ablation"
    else:
        return
    conditions = [c for c in conditions if c in data["aggregate"]]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15), constrained_layout=True)
    bar_panel(
        axes[0],
        data,
        conditions,
        "prequery_class_separation",
        "Pre-query class separation",
    )
    axes[0].set_title(f"Class separation ({title_suffix})")
    bar_panel(
        axes[1],
        data,
        conditions,
        "cue_to_prequery_cosine_retention",
        "Cue retention cosine",
    )
    axes[1].set_ylim(0, max(0.62, axes[1].get_ylim()[1]))
    axes[1].set_title(f"Cue retention ({title_suffix})")
    save_figure(fig, "mechanism_bars", made)


def plot_learning_curves(
    dev_data: dict[str, Any] | None,
    stress_data: dict[str, Any] | None,
    search_data: dict[str, Any] | None,
    made: list[str],
) -> None:
    source = stress_data or dev_data
    if source is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    ax = axes[0]
    conditions = ["heterogeneous_dev", "homogeneous_mean", "shuffled_dev", "no_plastic"]
    for cond in conditions:
        lc = source.get("aggregate", {}).get(cond, {}).get("learning_curve_accuracy")
        if not lc:
            continue
        xs = np.array(sorted(int(k) for k in lc), dtype=float)
        means = np.array([float(lc[str(int(k))]["mean"]) * 100.0 for k in xs])
        stds = np.array([float(lc[str(int(k))].get("std", 0.0)) * 100.0 for k in xs])
        ax.plot(xs, means, color=PALETTE.get(cond), lw=2.0, marker="o", ms=4, label=LABELS[cond].replace("\n", " "))
        ax.fill_between(xs, means - stds, means + stds, color=PALETTE.get(cond), alpha=0.16, linewidth=0)
    ax.set(xlabel="Training trials", ylabel="Readout accuracy (%)", ylim=(0, 103))
    ax.set_title("Learning curve")
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    difficulty = load_difficulty_curve()
    if difficulty:
        curves, tick_labels = difficulty
        for label, xs, means, ses, color in curves:
            ax.plot(xs, means, lw=2.0, marker="o", ms=4, label=label, color=color)
            ax.fill_between(xs, means - ses, means + ses, color=color, alpha=0.16, linewidth=0)
        ax.set_xticks(np.arange(len(tick_labels)))
        ax.set_xticklabels(tick_labels, rotation=25, ha="right")
        ax.set(xlabel="Difficulty regime", ylabel="Accuracy (%)", ylim=(0, 103))
        ax.set_title("Difficulty sweep")
        ax.legend(frameon=False)
        ax.grid(axis="y")
    elif search_data and search_data.get("search", {}).get("trace"):
        trace = search_data["search"]["trace"]
        xs = [int(row["eval"]) for row in trace]
        ys = [float(row["fitness"]) for row in trace]
        ax.plot(xs, ys, color=PALETTE["searched_heterogeneous"], lw=2.0, marker="o", ms=4)
        ax.set(xlabel="Gate-search evaluations", ylabel="Validation fitness")
        ax.set_title("Search trace fallback")
        ax.grid(axis="y")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "No difficulty or search trace data found", ha="center", va="center")

    save_figure(fig, "learning_difficulty_curves", made)


def load_difficulty_curve() -> tuple[
    list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str]], list[str]
] | None:
    summaries = sorted(DIFFICULTY_SWEEP_DIR.glob("*.json")) if DIFFICULTY_SWEEP_DIR.exists() else []
    for path in summaries:
        data = load_json(path)
        if not data:
            continue
        regime_curves = difficulty_from_regimes(data)
        if regime_curves:
            return regime_curves
        block = data.get("exp_d_difficulty", data.get("difficulty", data))
        if not isinstance(block, dict):
            continue
        rows: dict[str, list[tuple[float, float, float]]] = {}
        for raw_x, entry in block.items():
            if not isinstance(entry, dict):
                continue
            try:
                x = float(raw_x)
            except ValueError:
                continue
            for cond, label in (
                ("heterogeneous_dev", "Heterogeneous"),
                ("searched_heterogeneous", "Searched heterogeneous"),
                ("no_plastic", "No plasticity"),
                ("no_plasticity", "No plasticity"),
                ("homogeneous_mean", "Homogeneous"),
            ):
                metric_row = entry.get(cond)
                if isinstance(metric_row, dict) and "mean" in metric_row:
                    rows.setdefault(label, []).append(
                        (
                            x,
                            float(metric_row["mean"]) * 100.0,
                            float(metric_row.get("se", metric_row.get("std", 0.0))) * 100.0,
                        )
                    )
        if rows:
            curves = []
            colors = ["#006d77", "#444444", "#6d6875", "#d7822e"]
            for color, (label, points) in zip(colors, rows.items(), strict=False):
                points = sorted(points)
                arr = np.asarray(points, dtype=float)
                curves.append((label, arr[:, 0], arr[:, 1], arr[:, 2], color))
            return curves, [str(int(x)) for x in curves[0][1]]
    return None


def difficulty_from_regimes(
    data: dict[str, Any],
) -> tuple[list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str]], list[str]] | None:
    regimes = data.get("regimes")
    if not isinstance(regimes, list):
        return None
    preferred_order = [
        "compound_easy",
        "delay_short",
        "baseline_stress",
        "delay_long",
        "compound_hard",
    ]
    by_name = {row.get("name"): row for row in regimes if isinstance(row, dict)}
    selected = [by_name[name] for name in preferred_order if name in by_name]
    if len(selected) < 3:
        selected = [row for row in regimes if isinstance(row, dict)]
    if not selected:
        return None

    conditions = [
        ("searched_heterogeneous", "Searched heterogeneous", "#006d77"),
        ("homogeneous_mean", "Homogeneous", "#6d6875"),
        ("shuffled_searched", "Shuffled", "#d7822e"),
        ("no_plasticity", "No plasticity", "#444444"),
    ]
    curves = []
    xs = np.arange(len(selected), dtype=float)
    for condition, label, color in conditions:
        means = []
        errs = []
        for regime in selected:
            row = regime.get("aggregate", {}).get(condition, {}).get("readout_accuracy")
            if not isinstance(row, dict):
                means = []
                break
            means.append(float(row["mean"]) * 100.0)
            errs.append(float(row.get("std", 0.0)) * 100.0)
        if means:
            curves.append((label, xs, np.asarray(means), np.asarray(errs), color))

    tick_labels = [str(row.get("name", f"regime_{idx}")).replace("_", "\n") for idx, row in enumerate(selected)]
    return (curves, tick_labels) if curves else None


def write_manifest(inputs: dict[str, bool], made: list[str]) -> None:
    manifest = {
        "inputs": inputs,
        "outputs": made,
        "notes": [
            "Gate profiles are regenerated from the same positional morphogen formulas used by the dev_plasticity and plasticity_gate_search scripts.",
            "If paper_sweeps/difficulty_sweep/results is empty, learning_difficulty_curves uses the gate-search trace as the second panel.",
        ],
    }
    with (HERE / "figure_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")


def write_readme(made: list[str], inputs: dict[str, bool]) -> None:
    lines = [
        "# Figure Pipeline",
        "",
        "Generates paper-ready PNG and PDF figures from existing experiment result JSONs.",
        "",
        "## Run",
        "",
        "```bash",
        "python experiments/sweeps/figure_pipeline/generate_figures.py",
        "```",
        "",
        "## Inputs",
        "",
    ]
    for path, exists in inputs.items():
        if isinstance(exists, bool):
            status = "found" if exists else "missing"
        else:
            status = str(exists)
        lines.append(f"- `{path}`: {status}")
    lines.extend(
        [
            "",
            "## Outputs",
            "",
        ]
    )
    for rel in made:
        lines.append(f"- `{rel}`")
    lines.extend(
        [
            "",
            "## Fallbacks",
            "",
            "The pipeline prefers `plasticity_gate_search` for the main accuracy bars and "
            "`paper_sweeps/mechanism_ablation` for the mechanism bars. If those files are absent, "
            "it falls back to `dev_plasticity_stress`; if stress data is absent, the learning curve "
            "can still use `dev_plasticity_results`.",
            "",
            "Difficulty-sweep data is optional. When `paper_sweeps/difficulty_sweep/results` has no usable JSON, "
            "`learning_difficulty_curves` uses the available gate-search trace as the second panel.",
            "",
        ]
    )
    with (HERE / "README.md").open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    global OUTPUT_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    OUTPUT_DIR = args.output_dir

    style()
    dev_data = load_json(DEV_RESULTS)
    stress_data = load_json(DEV_STRESS)
    search_data = load_json(GATE_SEARCH)
    mechanism_data = load_json(MECHANISM_ABLATION)
    sweep_jsons = [
        p
        for p in sorted((WORKSHOP_ROOT / "paper_sweeps").rglob("*.json"))
        if "figure_pipeline" not in p.parts
    ]
    inputs = {
        str(DEV_RESULTS.relative_to(WORKSHOP_ROOT)): dev_data is not None,
        str(DEV_STRESS.relative_to(WORKSHOP_ROOT)): stress_data is not None,
        str(GATE_SEARCH.relative_to(WORKSHOP_ROOT)): search_data is not None,
        str(MECHANISM_ABLATION.relative_to(WORKSHOP_ROOT)): mechanism_data is not None,
        str(DIFFICULTY_SWEEP_DIR.relative_to(WORKSHOP_ROOT)): any(DIFFICULTY_SWEEP_DIR.glob("*.json"))
        if DIFFICULTY_SWEEP_DIR.exists()
        else False,
        "paper_sweeps_json_files_found": len(sweep_jsons),
    }

    made: list[str] = []
    plot_gate_profile(search_data, made)
    plot_accuracy_bars(search_data, stress_data, made)
    plot_mechanism_bars(mechanism_data, search_data, stress_data, made)
    plot_learning_curves(dev_data, stress_data, search_data, made)
    write_manifest(inputs, made)
    write_readme(made, inputs)

    print("Generated:")
    for path in made:
        print(f"  {path}")


if __name__ == "__main__":
    main()
