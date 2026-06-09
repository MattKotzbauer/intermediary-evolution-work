#!/usr/bin/env python3
"""NumPy-only paired statistics for the developmental plasticity paper."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sign_test_two_sided(deltas: np.ndarray) -> float:
    nonzero = deltas[np.abs(deltas) > 1e-12]
    n = nonzero.size
    if n == 0:
        return 1.0
    k = int(min(np.sum(nonzero > 0), np.sum(nonzero < 0)))
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return float(min(1.0, 2.0 * prob))


def bootstrap_ci(deltas: np.ndarray, seed: int = 0, n_boot: int = 20000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, deltas.size, size=(n_boot, deltas.size))
    means = deltas[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def paired_summary(values: np.ndarray, baseline: np.ndarray) -> dict[str, float]:
    deltas = values - baseline
    ci_lo, ci_hi = bootstrap_ci(deltas)
    sd = float(np.std(deltas, ddof=1)) if deltas.size > 1 else 0.0
    return {
        "mean_delta": float(np.mean(deltas)),
        "std_delta": sd,
        "cohens_dz": float(np.mean(deltas) / sd) if sd > 1e-12 else float("inf"),
        "bootstrap_ci95_low": ci_lo,
        "bootstrap_ci95_high": ci_hi,
        "sign_test_p": sign_test_two_sided(deltas),
        "wins": int(np.sum(deltas > 0)),
        "losses": int(np.sum(deltas < 0)),
        "ties": int(np.sum(np.abs(deltas) <= 1e-12)),
        "n": int(deltas.size),
    }


def extract(data: dict, condition: str, metric: str) -> np.ndarray:
    return np.asarray(
        [row["conditions"][condition][metric] for row in data["per_seed"]],
        dtype=np.float64,
    )


def audit_dataset(name: str, data: dict, lead: str, baselines: list[str]) -> dict:
    metrics = [
        "readout_accuracy",
        "prequery_class_separation",
        "cue_to_prequery_cosine_retention",
    ]
    out = {}
    for metric in metrics:
        lead_values = extract(data, lead, metric)
        out[metric] = {
            baseline: paired_summary(lead_values, extract(data, baseline, metric))
            for baseline in baselines
        }
    return {
        "name": name,
        "lead_condition": lead,
        "baselines": baselines,
        "metrics": out,
    }


def line_for(result: dict, metric: str, baseline: str) -> str:
    s = result["metrics"][metric][baseline]
    return (
        f"- vs `{baseline}`: delta {s['mean_delta']:+.3f} "
        f"[{s['bootstrap_ci95_low']:+.3f}, {s['bootstrap_ci95_high']:+.3f}], "
        f"dz={s['cohens_dz']:.2f}, sign p={s['sign_test_p']:.4f}, "
        f"wins/losses/ties={s['wins']}/{s['losses']}/{s['ties']}."
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    searched = load("plasticity_gate_search/results/plasticity_gate_search_results.json")
    stress = load("dev_plasticity/results/dev_plasticity_stress.json")

    results = {
        "plasticity_gate_search": audit_dataset(
            "plasticity_gate_search",
            searched,
            "searched_heterogeneous",
            [
                "homogeneous_mean",
                "shuffled_searched",
                "random_expression_field",
                "random_gate_field",
                "no_plasticity",
            ],
        ),
        "hand_stress": audit_dataset(
            "hand_stress",
            stress,
            "heterogeneous_dev",
            ["homogeneous_mean", "shuffled_dev", "no_plastic"],
        ),
    }
    (OUT / "stats_audit.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Statistical Audit",
        "",
        "Paired statistics computed from per-seed JSON outputs. Confidence intervals are percentile bootstrap CIs over seed-paired mean deltas; p-values are exact two-sided sign tests.",
        "",
        "## Searched four-gene gate",
        "",
        "Readout accuracy:",
    ]
    for baseline in results["plasticity_gate_search"]["baselines"]:
        lines.append(line_for(results["plasticity_gate_search"], "readout_accuracy", baseline))
    lines.extend(["", "Pre-query class separation:"])
    for baseline in ["homogeneous_mean", "shuffled_searched", "random_gate_field"]:
        lines.append(line_for(results["plasticity_gate_search"], "prequery_class_separation", baseline))
    lines.extend(["", "## Hand-set stress run", "", "Readout accuracy:"])
    for baseline in results["hand_stress"]["baselines"]:
        lines.append(line_for(results["hand_stress"], "readout_accuracy", baseline))
    lines.extend(["", "Pre-query class separation:"])
    for baseline in ["homogeneous_mean", "shuffled_dev"]:
        lines.append(line_for(results["hand_stress"], "prequery_class_separation", baseline))
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'stats_audit.json'} and {OUT / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
