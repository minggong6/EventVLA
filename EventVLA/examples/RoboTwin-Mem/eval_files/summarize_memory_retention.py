"""Summarize CUP-Memory retention traces without simulator dependencies."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * quantile))
    return float(ordered[index])


def summarize_trace_files(paths: Iterable[Path]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "episodes": 0,
            "writes": 0,
            "overflow_writes": 0,
            "newest_rejected": 0,
            "evicted_entries": 0,
            "latencies_ms": [],
        }
    )

    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        policy = str(payload.get("retention_policy", "unknown"))
        task = str(payload.get("task_description") or "unknown_task")
        group = groups[(policy, task)]
        group["episodes"] += 1

        for record in payload.get("records", []):
            group["writes"] += 1
            candidate_steps = list(record.get("candidate_steps", []))
            capacity = int(record.get("capacity", payload.get("max_keyframe_images", 0)))
            if len(candidate_steps) > capacity:
                group["overflow_writes"] += 1
            if not bool(record.get("newest_candidate_retained", False)):
                group["newest_rejected"] += 1
            group["evicted_entries"] += len(record.get("evicted_steps", []))
            latency = record.get("selector_latency_ms")
            if latency is not None:
                group["latencies_ms"].append(float(latency))

    rows = []
    for (policy, task), group in sorted(groups.items()):
        writes = int(group["writes"])
        overflow_writes = int(group["overflow_writes"])
        latencies = list(group["latencies_ms"])
        rows.append(
            {
                "policy": policy,
                "task_description": task,
                "episodes": int(group["episodes"]),
                "writes": writes,
                "overflow_writes": overflow_writes,
                "newest_rejected": int(group["newest_rejected"]),
                "newest_rejection_rate": (
                    float(group["newest_rejected"]) / writes if writes else 0.0
                ),
                "evicted_entries": int(group["evicted_entries"]),
                "mean_selector_latency_ms": (
                    sum(latencies) / len(latencies) if latencies else 0.0
                ),
                "p95_selector_latency_ms": _percentile(latencies, 0.95),
            }
        )
    return rows


def _write_csv(rows: list[dict[str, Any]], output) -> None:
    fieldnames = [
        "policy",
        "task_description",
        "episodes",
        "writes",
        "overflow_writes",
        "newest_rejected",
        "newest_rejection_rate",
        "evicted_entries",
        "mean_selector_latency_ms",
        "p95_selector_latency_ms",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate EventVLA CUP-Memory retention JSON traces."
    )
    parser.add_argument(
        "trace_root",
        type=Path,
        help="A policy trace directory or the parent memory_retention directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV output path. The summary is printed to stdout otherwise.",
    )
    args = parser.parse_args()

    trace_paths = sorted(args.trace_root.rglob("episode_*.json"))
    if not trace_paths:
        parser.error(f"No episode_*.json traces found under {args.trace_root}")
    rows = summarize_trace_files(trace_paths)

    if args.output is None:
        _write_csv(rows, sys.stdout)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as handle:
            _write_csv(rows, handle)
        print(f"Wrote {len(rows)} summary rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
