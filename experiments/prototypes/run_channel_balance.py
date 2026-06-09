#!/usr/bin/env python3
"""
Fast channel-balance pilot for electrical/chemical gap-junction effects.

This deliberately avoids evolving individual G_gap edges.  It compares fixed
no-gap/random/expression-derived electrical bases while tuning only global
conductance, leak alpha, and chemical synaptic scale.  The task readout is a
ridge classifier trained on reservoir states, so the experiment stays cheap
enough for quick iteration.
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class Config:
    n_hidden: int = 50
    n_items: int = 8
    delay: int = 8
    train_trials: int = 512
    val_trials: int = 384
    test_trials: int = 1024
    seeds: tuple[int, ...] = tuple(range(8))
    tune_seeds: tuple[int, ...] = (0, 1, 2)
    search_candidates: int = 48
    recurrent_radius: float = 1.0
    input_scale: float = 1.25
    distractor_scale: float = 0.65
    distractor_prob: float = 0.35
    input_noise: float = 0.025
    fixed_alpha: float = 0.30
    fixed_syn_scale: float = 0.90
    fixed_gap_scale: float = 0.60
    ridge_l2: float = 0.08
    oscillation_objective_weight: float = 0.10
    free_run_steps: int = 96


CONDITIONS = {
    "no_gap": {
        "base": "zero",
        "evolved": (),
        "description": "No electrical current; fixed leak and chemical scale.",
    },
    "fixed_random_gap": {
        "base": "random",
        "evolved": (),
        "description": "Sparse random electrical base at a hand-set global scale.",
    },
    "random_gap_evolved_g": {
        "base": "random",
        "evolved": ("gap_scale",),
        "description": "Same sparse random base; evolve only one global conductance scalar.",
    },
    "random_gap_evolved_g_alpha_syn": {
        "base": "random",
        "evolved": ("gap_scale", "alpha", "syn_scale"),
        "description": "Same random base; evolve conductance, leak, and chemical scale.",
    },
    "expression_locality_evolved_g": {
        "base": "expression_locality",
        "evolved": ("gap_scale",),
        "description": "Expression/locality-derived base; evolve only global conductance.",
    },
    "expression_locality_evolved_g_alpha_syn": {
        "base": "expression_locality",
        "evolved": ("gap_scale", "alpha", "syn_scale"),
        "description": "Expression/locality base; evolve conductance, leak, and chemical scale.",
    },
}


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def balanced_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    preds = scores > 0.0
    labels_bool = labels.astype(bool)
    vals = []
    for cls in (False, True):
        idx = labels_bool == cls
        vals.append(float(np.mean(preds[idx] == labels_bool[idx])))
    return float(np.mean(vals))


def ridge_fit_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    l2: float,
) -> np.ndarray:
    x = np.column_stack([train_x, np.ones(train_x.shape[0])])
    target = train_y.astype(np.float64) * 2.0 - 1.0
    gram = x.T @ x
    reg = l2 * np.eye(gram.shape[0])
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(gram + reg, x.T @ target)
    return np.column_stack([eval_x, np.ones(eval_x.shape[0])]) @ weights


def spectral_radius(matrix: np.ndarray) -> float:
    eigvals = np.linalg.eigvals(matrix)
    return float(np.max(np.abs(eigvals)))


def coords_and_features(n: int) -> tuple[np.ndarray, np.ndarray]:
    width = 10
    height = int(math.ceil(n / width))
    xs = np.linspace(-1.0, 1.0, width)
    ys = np.linspace(-1.0, 1.0, height)
    coords = np.array([(x, y) for y in ys for x in xs], dtype=np.float64)[:n]
    x = coords[:, 0]
    y = coords[:, 1]
    phi = np.stack(
        [
            np.ones_like(x),
            x,
            y,
            x * y,
            x * x,
            y * y,
            np.sin(math.pi * x),
            np.cos(math.pi * x),
            np.sin(math.pi * y),
            np.cos(math.pi * y),
        ],
        axis=1,
    )
    return coords, phi


def normalize_gap_base(g: np.ndarray) -> np.ndarray:
    g = np.maximum(g, 0.0).copy()
    np.fill_diagonal(g, 0.0)
    g = 0.5 * (g + g.T)
    degree = np.sum(g, axis=1)
    mean_degree = float(np.mean(degree))
    if mean_degree > 1e-12:
        g /= mean_degree
    return g


def make_gap_bases(seed: int, cfg: Config) -> dict[str, np.ndarray]:
    n = cfg.n_hidden
    rng = np.random.default_rng(seed + 1000)
    zero = np.zeros((n, n), dtype=np.float64)

    coords, phi = coords_and_features(n)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    random_mask = rng.random((n, n)) < (200 / (n * (n - 1) / 2))
    random_mask = np.triu(random_mask, 1)
    random_gap = random_mask * rng.lognormal(mean=-0.15, sigma=0.45, size=(n, n))
    random_gap = random_gap + random_gap.T
    random_gap *= np.exp(-0.35 * dmat)

    # A fixed compact expression rule, not fitted to direct-evolved edges.
    expr_weights = np.array(
        [
            [0.8, -0.3, 0.2, 0.5],
            [1.2, 0.1, -0.8, 0.2],
            [-0.2, 1.0, 0.5, -0.4],
            [0.6, -0.7, 0.4, 0.1],
            [-0.4, 0.9, -0.5, 0.7],
            [0.3, 0.2, 0.9, -0.8],
            [0.7, 0.4, -0.1, -0.6],
            [-0.6, 0.5, 0.8, 0.2],
            [0.2, -0.9, 0.6, 0.5],
            [0.5, 0.3, -0.7, 0.9],
        ],
        dtype=np.float64,
    )
    expr = np.tanh(phi @ expr_weights)
    compat = expr @ np.diag([1.0, 0.75, -0.35, 0.55]) @ expr.T
    compat = 0.5 * (compat + compat.T)
    locality = np.exp(-((dmat / 0.82) ** 2))
    expression_gap = np.log1p(np.exp(compat - 0.35)) * locality
    np.fill_diagonal(expression_gap, 0.0)

    return {
        "zero": zero,
        "random": normalize_gap_base(random_gap),
        "expression_locality": normalize_gap_base(expression_gap),
    }


def make_chemical_reservoir(seed: int, cfg: Config) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 2000)
    n = cfg.n_hidden
    k = cfg.n_items
    coords, _ = coords_and_features(n)
    x = coords[:, 0]
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    local = np.exp(-((dmat / 0.95) ** 2))

    w_rec = rng.normal(0.0, 1.0, size=(n, n)) * local
    np.fill_diagonal(w_rec, 0.0)
    radius = spectral_radius(w_rec)
    w_rec *= cfg.recurrent_radius / max(radius, 1e-12)

    n_inputs = k + 1
    w_in = rng.normal(0.0, 0.08, size=(n, n_inputs))
    sample_band = np.exp(-((x + 0.42) / 0.58) ** 2)
    probe_band = np.exp(-((x - 0.32) / 0.62) ** 2)
    item_vectors = rng.normal(0.0, 1.0, size=(k, n))
    item_vectors /= np.linalg.norm(item_vectors, axis=1, keepdims=True) + 1e-12
    for item in range(k):
        w_in[:, item] += cfg.input_scale * sample_band * item_vectors[item] * math.sqrt(n)
        w_in[:, item] += 0.35 * cfg.input_scale * probe_band * item_vectors[item] * math.sqrt(n)
    w_in[:, -1] += 0.7 * rng.normal(0.0, 1.0, size=n) * probe_band

    return {
        "w_rec": w_rec,
        "w_in": w_in,
        "bias": rng.normal(0.0, 0.025, size=n),
    }


def make_dmts_trials(seed: int, n_trials: int, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = cfg.n_items
    t_steps = cfg.delay + 2
    inputs = rng.normal(0.0, cfg.input_noise, size=(n_trials, t_steps, k + 1))
    labels = np.zeros(n_trials, dtype=np.int64)

    for idx in range(n_trials):
        sample = int(rng.integers(0, k))
        is_match = idx % 2 == 0
        labels[idx] = int(is_match)
        if is_match:
            probe = sample
        else:
            offset = int(rng.integers(1, k))
            probe = (sample + offset) % k

        inputs[idx, 0, sample] += 1.0
        for t in range(1, cfg.delay + 1):
            if rng.random() < cfg.distractor_prob:
                distractor = int(rng.integers(0, k))
                inputs[idx, t, distractor] += cfg.distractor_scale
        inputs[idx, -1, probe] += 1.0
        inputs[idx, -1, -1] += 1.0

    perm = rng.permutation(n_trials)
    return inputs[perm].astype(np.float64), labels[perm]


def params_from_vector(
    evolved: tuple[str, ...],
    vector: np.ndarray,
    cfg: Config,
) -> dict[str, float]:
    params = {
        "gap_scale": 0.0,
        "alpha": cfg.fixed_alpha,
        "syn_scale": cfg.fixed_syn_scale,
    }
    if "gap_scale" not in evolved:
        params["gap_scale"] = cfg.fixed_gap_scale
    pos = 0
    for name in evolved:
        raw = float(vector[pos])
        pos += 1
        if name == "gap_scale":
            params[name] = float(math.exp(raw))
        elif name == "alpha":
            params[name] = float(0.06 + 0.72 / (1.0 + math.exp(-raw)))
        elif name == "syn_scale":
            params[name] = float(math.exp(raw))
        else:
            raise ValueError(name)
    return params


def default_params(condition: str, cfg: Config) -> dict[str, float]:
    params = {
        "gap_scale": 0.0,
        "alpha": cfg.fixed_alpha,
        "syn_scale": cfg.fixed_syn_scale,
    }
    if condition != "no_gap":
        params["gap_scale"] = cfg.fixed_gap_scale
    return params


def simulate(
    inputs: np.ndarray,
    reservoir: dict[str, np.ndarray],
    gap_base: np.ndarray,
    params: dict[str, float],
) -> np.ndarray:
    batch, t_steps, _ = inputs.shape
    n = reservoir["w_rec"].shape[0]
    h = np.zeros((batch, n), dtype=np.float64)
    states = np.zeros((batch, t_steps, n), dtype=np.float64)
    degree = np.sum(gap_base, axis=1)

    w_rec = reservoir["w_rec"] * params["syn_scale"]
    w_in = reservoir["w_in"]
    bias = reservoir["bias"]
    alpha = params["alpha"]
    gap_scale = params["gap_scale"]

    for t in range(t_steps):
        syn = h @ w_rec.T
        gap = gap_scale * (h @ gap_base.T - h * degree)
        drive = inputs[:, t, :] @ w_in.T
        target = np.tanh(syn + gap + drive + bias)
        h = (1.0 - alpha) * h + alpha * target
        states[:, t, :] = h
    return states


def high_band_metrics(states: np.ndarray) -> dict[str, float]:
    series = states - np.mean(states, axis=1, keepdims=True)
    fft = np.fft.rfft(series, axis=1)
    power = np.mean(np.abs(fft) ** 2, axis=(0, 2))
    if power.shape[0] <= 2:
        return {"high_band_power": 0.0, "spectral_centroid": 0.0}
    freqs = np.fft.rfftfreq(series.shape[1])
    power[0] = 0.0
    total = float(np.sum(power) + 1e-12)
    high = float(np.sum(power[freqs >= 0.25]) / total)
    centroid = float(np.sum(freqs * power) / total)
    return {"high_band_power": high, "spectral_centroid": centroid}


def lag_autocorr(states: np.ndarray, lag: int) -> float:
    if states.shape[1] <= lag:
        return 0.0
    a = states[:, :-lag, :].reshape(-1, states.shape[-1])
    b = states[:, lag:, :].reshape(-1, states.shape[-1])
    numerator = np.sum(a * b, axis=1)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    return float(np.mean(numerator / denom))


def free_run_states(
    seed: int,
    reservoir: dict[str, np.ndarray],
    gap_base: np.ndarray,
    params: dict[str, float],
    cfg: Config,
) -> np.ndarray:
    rng = np.random.default_rng(seed + 5000)
    inputs = rng.normal(
        0.0,
        cfg.input_noise,
        size=(256, cfg.free_run_steps, cfg.n_items + 1),
    )
    for trial in range(inputs.shape[0]):
        item = int(rng.integers(0, cfg.n_items))
        inputs[trial, 0, item] += 1.0
    return simulate(inputs, reservoir, gap_base, params)


def evaluate_condition_seed(
    condition: str,
    params: dict[str, float],
    seed: int,
    cfg: Config,
    split: str,
) -> dict[str, float]:
    bases = make_gap_bases(seed, cfg)
    reservoir = make_chemical_reservoir(seed, cfg)
    base_name = CONDITIONS[condition]["base"]
    gap_base = bases[base_name]

    train_x, train_y = make_dmts_trials(seed + 10_000, cfg.train_trials, cfg)
    n_eval = cfg.val_trials if split == "val" else cfg.test_trials
    eval_offset = 20_000 if split == "val" else 30_000
    eval_x, eval_y = make_dmts_trials(seed + eval_offset, n_eval, cfg)

    train_states = simulate(train_x, reservoir, gap_base, params)
    eval_states = simulate(eval_x, reservoir, gap_base, params)
    scores = ridge_fit_predict(
        train_states[:, -1, :],
        train_y,
        eval_states[:, -1, :],
        cfg.ridge_l2,
    )
    bacc = balanced_accuracy(scores, eval_y)
    raw_acc = float(np.mean((scores > 0.0) == eval_y.astype(bool)))

    free_states = free_run_states(seed, reservoir, gap_base, params, cfg)
    oscillation = high_band_metrics(free_states)
    autocorr = lag_autocorr(free_states, cfg.delay)
    saturation = float(np.mean(np.abs(free_states) > 0.97))
    state_abs = float(np.mean(np.abs(free_states)))

    objective = (
        bacc
        + cfg.oscillation_objective_weight * oscillation["high_band_power"]
        + 0.03 * abs(autocorr)
        - 0.25 * saturation
    )
    return {
        "balanced_accuracy": bacc,
        "accuracy": raw_acc,
        "high_band_power": oscillation["high_band_power"],
        "spectral_centroid": oscillation["spectral_centroid"],
        "lag8_autocorr": autocorr,
        "state_abs_mean": state_abs,
        "saturation_fraction": saturation,
        "objective": float(objective),
    }


def candidate_vectors(evolved: tuple[str, ...], cfg: Config, seed: int) -> list[np.ndarray]:
    if not evolved:
        return [np.zeros(0, dtype=np.float64)]
    rng = np.random.default_rng(seed)
    vectors: list[np.ndarray] = []

    if evolved == ("gap_scale",):
        grid = np.linspace(math.log(0.03), math.log(3.2), cfg.search_candidates)
        vectors.extend(np.array([g], dtype=np.float64) for g in grid)
        return vectors

    defaults = {
        "gap_scale": math.log(cfg.fixed_gap_scale),
        "alpha": math.log((cfg.fixed_alpha - 0.06) / (0.78 - cfg.fixed_alpha)),
        "syn_scale": math.log(cfg.fixed_syn_scale),
    }
    vectors.append(np.array([defaults[name] for name in evolved], dtype=np.float64))
    for _ in range(cfg.search_candidates - 1):
        vals = []
        for name in evolved:
            if name == "gap_scale":
                vals.append(rng.uniform(math.log(0.03), math.log(3.2)))
            elif name == "alpha":
                alpha = rng.uniform(0.08, 0.74)
                vals.append(math.log((alpha - 0.06) / (0.78 - alpha)))
            elif name == "syn_scale":
                vals.append(rng.uniform(math.log(0.25), math.log(1.7)))
        vectors.append(np.array(vals, dtype=np.float64))
    return vectors


def tune_condition(condition: str, cfg: Config) -> dict:
    evolved = tuple(CONDITIONS[condition]["evolved"])
    if not evolved:
        params = default_params(condition, cfg)
        return {
            "params": params,
            "evolved_param_count": 0,
            "search": [],
        }

    records = []
    for idx, vector in enumerate(candidate_vectors(evolved, cfg, seed=42_000 + len(condition))):
        params = params_from_vector(evolved, vector, cfg)
        vals = [
            evaluate_condition_seed(condition, params, seed, cfg, split="val")
            for seed in cfg.tune_seeds
        ]
        objective = float(np.mean([v["objective"] for v in vals]))
        record = {
            "candidate": idx,
            "vector": vector.tolist(),
            "params": params,
            "mean_objective": objective,
            "mean_balanced_accuracy": float(np.mean([v["balanced_accuracy"] for v in vals])),
            "mean_high_band_power": float(np.mean([v["high_band_power"] for v in vals])),
            "mean_lag8_autocorr": float(np.mean([v["lag8_autocorr"] for v in vals])),
        }
        records.append(record)
    records.sort(key=lambda r: r["mean_objective"], reverse=True)
    return {
        "params": records[0]["params"],
        "evolved_param_count": len(evolved),
        "search": records[:10],
    }


def evaluate_final(condition: str, params: dict[str, float], cfg: Config) -> dict:
    per_seed = []
    for seed in cfg.seeds:
        metrics = evaluate_condition_seed(condition, params, seed, cfg, split="test")
        per_seed.append({"seed": seed, **metrics})

    metric_names = [
        "balanced_accuracy",
        "accuracy",
        "high_band_power",
        "spectral_centroid",
        "lag8_autocorr",
        "state_abs_mean",
        "saturation_fraction",
    ]
    return {
        "params": params,
        "aggregate": {
            name: summarize([row[name] for row in per_seed]) for name in metric_names
        },
        "per_seed": per_seed,
    }


def aggregate_deltas(results: dict) -> dict:
    baseline = results["conditions"]["no_gap"]["per_seed"]
    baseline_by_seed = {row["seed"]: row for row in baseline}
    deltas = {}
    for condition, data in results["conditions"].items():
        if condition == "no_gap":
            continue
        condition_deltas = {}
        for metric in ("balanced_accuracy", "high_band_power", "lag8_autocorr"):
            vals = [
                row[metric] - baseline_by_seed[row["seed"]][metric]
                for row in data["per_seed"]
            ]
            condition_deltas[f"{metric}_minus_no_gap"] = summarize(vals)
        deltas[condition] = condition_deltas
    return deltas


def write_findings(results: dict, path: Path) -> None:
    agg = results["conditions"]
    deltas = results["paired_deltas"]
    lines = [
        "# Channel Balance Pilot",
        "",
        "This fast experiment tests whether global electrical/chemical channel balance can recover oscillatory or DMTS effects without evolving individual gap-junction edges.",
        "",
        "## Setup",
        "",
        f"- Hidden units: {results['config']['n_hidden']}; DMTS delay: {results['config']['delay']}; seeds: {len(results['config']['seeds'])}.",
        "- Chemical recurrent weights and gap bases are fixed per seed; only the readout is fit by ridge regression.",
        "- Evolved conditions tune at most three scalars: global electrical conductance, leak alpha, and chemical synaptic scale.",
        "",
        "## Results",
        "",
        "| Condition | Evolved params | Gap scale | Alpha | Syn scale | DMTS balanced acc | High-band power | Lag-8 autocorr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        data = agg[condition]
        params = data["params"]
        bacc = data["aggregate"]["balanced_accuracy"]
        high = data["aggregate"]["high_band_power"]
        lag = data["aggregate"]["lag8_autocorr"]
        lines.append(
            f"| `{condition}` | {results['tuning'][condition]['evolved_param_count']} | "
            f"{params['gap_scale']:.3f} | {params['alpha']:.3f} | {params['syn_scale']:.3f} | "
            f"{bacc['mean']:.3f} +/- {bacc['std']:.3f} | "
            f"{high['mean']:.3f} +/- {high['std']:.3f} | "
            f"{lag['mean']:.3f} +/- {lag['std']:.3f} |"
        )

    lines.extend(["", "## Paired Deltas vs No-Gap", ""])
    for condition, condition_deltas in deltas.items():
        acc = condition_deltas["balanced_accuracy_minus_no_gap"]
        high = condition_deltas["high_band_power_minus_no_gap"]
        lag = condition_deltas["lag8_autocorr_minus_no_gap"]
        lines.append(
            f"- `{condition}`: DMTS {acc['mean']:+.3f} +/- {acc['std']:.3f}; "
            f"high-band {high['mean']:+.3f} +/- {high['std']:.3f}; "
            f"lag-8 autocorr {lag['mean']:+.3f} +/- {lag['std']:.3f}."
        )

    best_acc = max(
        CONDITIONS,
        key=lambda name: agg[name]["aggregate"]["balanced_accuracy"]["mean"],
    )
    best_osc = max(
        CONDITIONS,
        key=lambda name: agg[name]["aggregate"]["high_band_power"]["mean"],
    )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Best DMTS condition: `{best_acc}` at {agg[best_acc]['aggregate']['balanced_accuracy']['mean']:.3f} mean balanced accuracy.",
            f"- Strongest oscillatory condition: `{best_osc}` at {agg[best_osc]['aggregate']['high_band_power']['mean']:.3f} mean high-band power.",
            "- This is a lower-parameter channel-balance screen, not a replacement for the direct-G experiments. A positive result here means a follow-up should tune the same scalars during BPTT on the original GapRNN task; a negative result suggests the edge structure itself is doing more work.",
            "",
            f"Runtime: {results['runtime_seconds']:.2f} seconds.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(results_path: Path, findings_path: Path) -> dict:
    cfg = Config()
    start = time.perf_counter()
    tuning = {}
    final = {}
    for condition in CONDITIONS:
        tuning[condition] = tune_condition(condition, cfg)
        final[condition] = evaluate_final(condition, tuning[condition]["params"], cfg)
        print(
            f"{condition}: params={tuning[condition]['params']} "
            f"bacc={final[condition]['aggregate']['balanced_accuracy']['mean']:.3f} "
            f"high={final[condition]['aggregate']['high_band_power']['mean']:.3f}",
            flush=True,
        )

    elapsed = time.perf_counter() - start
    results = {
        "config": asdict(cfg),
        "conditions_metadata": CONDITIONS,
        "tuning": tuning,
        "conditions": final,
        "runtime_seconds": elapsed,
    }
    results["paired_deltas"] = aggregate_deltas(results)

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_findings(results, findings_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS_DIR / "channel_balance_results.json",
    )
    parser.add_argument(
        "--findings",
        type=Path,
        default=ROOT / "CHANNEL_BALANCE_FINDINGS.md",
    )
    args = parser.parse_args()
    results = run(args.results, args.findings)
    print(
        f"wrote {args.results} and {args.findings}; "
        f"runtime {results['runtime_seconds']:.2f}s"
    )


if __name__ == "__main__":
    main()
