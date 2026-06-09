#!/usr/bin/env python3
"""Aggregate chunked phase 3 binding runs into final report files."""
from __future__ import annotations

import json
from pathlib import Path

import run_binding_deep as deep


TASK_FILES = [
    "qk2_easy_final_query_result.json",
    "qk2_hard_variable_query_two_streams_result.json",
    "qk3_easy_final_query_result.json",
    "qk3_hard_variable_query_two_streams_result.json",
    "qk3_query_position_generalization_result.json",
    "qk2_key_value_swap_generalization_result.json",
]


def main() -> None:
    payloads = []
    for name in TASK_FILES:
        payloads.append(json.loads((deep.RESULTS / name).read_text(encoding="utf-8")))

    first = payloads[0]
    tasks = []
    runtime = 0.0
    for payload in payloads:
        tasks.extend(payload["tasks"])
        runtime += float(payload["runtime_seconds"])

    merged = {
        "config": first["config"],
        "args": first["args"] | {"chunked_task_files": TASK_FILES},
        "lead_weights": first["lead_weights"],
        "tasks": tasks,
        "recommendation": deep.make_recommendation(tasks),
        "runtime_seconds": runtime,
    }

    deep.RESULTS.mkdir(parents=True, exist_ok=True)
    (deep.RESULTS / "binding_deep_results.json").write_text(
        json.dumps(merged, indent=2) + "\n", encoding="utf-8"
    )
    deep.write_csvs(merged)
    deep.write_markdown(merged)
    print(f"aggregated {len(tasks)} tasks into {deep.RESULTS / 'binding_deep_results.json'}")


if __name__ == "__main__":
    main()
