"""Turn `cmem-bench` JSON output into report-ready tables.

Deliberately does no smoothing, no curve fitting, and no cherry-picking:
every number printed traces back to one measured trial in the input file.
Percentiles come from the Rust harness (nearest-rank over real samples);
this module only formats and derives ratios.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def load(path: str | Path) -> dict[str, Any]:
    with open(path) as handle:
        return json.load(handle)


def _us(nanoseconds: float) -> str:
    return f"{nanoseconds / 1000.0:,.1f}"


def _ops(value: float) -> str:
    return f"{value:,.0f}"


@dataclass(frozen=True)
class SweepAnalysis:
    """Derived findings a reader would otherwise have to compute by hand."""

    crossover_threads: int | None
    max_throughput_ratio: float
    max_throughput_ratio_threads: int
    max_tail_ratio: float
    max_tail_ratio_threads: int
    all_converged: bool

    @staticmethod
    def of(report: dict[str, Any]) -> "SweepAnalysis":
        points = report["points"]
        crossover = None
        for point in points:
            if point["crdt_throughput"]["median"] > point["lock_throughput"]["median"]:
                crossover = point["threads"]
                break

        def throughput_ratio(point: dict[str, Any]) -> float:
            return point["crdt_throughput"]["median"] / point["lock_throughput"]["median"]

        def tail_ratio(point: dict[str, Any]) -> float:
            return point["lock"]["write_latency"]["p99_ns"] / max(
                point["crdt"]["write_latency"]["p99_ns"], 1
            )

        best_throughput = max(points, key=throughput_ratio)
        best_tail = max(points, key=tail_ratio)
        return SweepAnalysis(
            crossover_threads=crossover,
            max_throughput_ratio=throughput_ratio(best_throughput),
            max_throughput_ratio_threads=best_throughput["threads"],
            max_tail_ratio=tail_ratio(best_tail),
            max_tail_ratio_threads=best_tail["threads"],
            all_converged=all(p["crdt"]["converged"] for p in points),
        )


def format_machine(report: dict[str, Any]) -> str:
    machine = report["machine"]
    config = report["config"]
    memory_gb = round(int(machine["memory_bytes"]) / 2**30)
    return "\n".join(
        [
            f"- **CPU**: {machine['cpu']} ({machine['logical_cores']} logical cores)",
            f"- **Memory**: {memory_gb} GB",
            f"- **Platform**: {machine['arch']} {machine['os']}, {machine['rustc_profile']} build",
            f"- **Workload**: {config['total_ops']:,} inserts per trial, "
            f"split evenly across threads; {config['trials']} trials per point "
            f"(median reported); delta broadcast every {config['sync_every']} writes",
        ]
    )


def format_sweep_table(report: dict[str, Any]) -> str:
    """Throughput and latency, CRDT vs. global lock, per thread count."""
    header = (
        "| threads | CRDT ops/s | lock ops/s | ratio | CRDT p50 µs | lock p50 µs "
        "| CRDT p99 µs | lock p99 µs | tail ratio |\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = []
    for point in report["points"]:
        crdt_tps = point["crdt_throughput"]["median"]
        lock_tps = point["lock_throughput"]["median"]
        crdt_lat = point["crdt"]["write_latency"]
        lock_lat = point["lock"]["write_latency"]
        rows.append(
            f"| {point['threads']} | {_ops(crdt_tps)} | {_ops(lock_tps)} "
            f"| {crdt_tps / lock_tps:.2f}× "
            f"| {_us(crdt_lat['p50_ns'])} | {_us(lock_lat['p50_ns'])} "
            f"| {_us(crdt_lat['p99_ns'])} | {_us(lock_lat['p99_ns'])} "
            f"| {lock_lat['p99_ns'] / max(crdt_lat['p99_ns'], 1):.1f}× |"
        )
    return "\n".join([header, *rows])


def format_replication_table(report: dict[str, Any]) -> str:
    """The costs the CRDT pays for having no lock: staleness and convergence."""
    header = (
        "| threads | convergence ms | staleness p50 µs | staleness p99 µs "
        "| staleness max µs | sync p99 µs | converged |\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    )
    rows = []
    for point in report["points"]:
        crdt = point["crdt"]
        staleness = crdt["staleness"]
        sync = crdt["sync_latency"]
        stale_cells = (
            f"{_us(staleness['p50_ns'])} | {_us(staleness['p99_ns'])} | {_us(staleness['max_ns'])}"
            if staleness
            else "— | — | —"
        )
        rows.append(
            f"| {point['threads']} | {crdt['convergence_ms']:.2f} | {stale_cells} "
            f"| {_us(sync['p99_ns']) if sync else '—'} "
            f"| {'yes' if crdt['converged'] else '**NO**'} |"
        )
    return "\n".join([header, *rows])


def format_sensitivity_table(reports: list[dict[str, Any]]) -> str:
    """Effect of delta batch size, at a fixed thread count."""
    header = (
        "| sync every N writes | CRDT ops/s | write p99 µs | staleness p50 µs "
        "| staleness p99 µs | convergence ms |\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = []
    for report in sorted(reports, key=lambda r: r["config"]["sync_every"]):
        point = report["points"][0]
        crdt = point["crdt"]
        staleness = crdt["staleness"]
        rows.append(
            f"| {report['config']['sync_every']} "
            f"| {_ops(point['crdt_throughput']['median'])} "
            f"| {_us(crdt['write_latency']['p99_ns'])} "
            f"| {_us(staleness['p50_ns']) if staleness else '—'} "
            f"| {_us(staleness['p99_ns']) if staleness else '—'} "
            f"| {crdt['convergence_ms']:.2f} |"
        )
    return "\n".join([header, *rows])
