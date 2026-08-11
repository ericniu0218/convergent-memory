"""Tests for benchmark report formatting.

The formatter must not invent, smooth, or reorder numbers, so these tests
pin the derived quantities (ratios, crossover point) against a small
synthetic report whose expected values are obvious by inspection.
"""

from convergent_memory.bench_analysis import (
    SweepAnalysis,
    format_sensitivity_table,
    format_sweep_table,
)
from convergent_memory.bench_analysis.report import format_replication_table


def latency(p50: int, p99: int) -> dict:
    return {
        "count": 10,
        "mean_ns": float(p50),
        "min_ns": 1,
        "p50_ns": p50,
        "p90_ns": p99,
        "p99_ns": p99,
        "p999_ns": p99,
        "max_ns": p99,
    }


def point(threads: int, crdt_tps: float, lock_tps: float, crdt_p99: int, lock_p99: int) -> dict:
    return {
        "threads": threads,
        "ops_executed": 1000,
        "crdt_throughput": {"median": crdt_tps, "min": crdt_tps, "max": crdt_tps},
        "lock_throughput": {"median": lock_tps, "min": lock_tps, "max": lock_tps},
        "crdt": {
            "throughput_ops_per_sec": crdt_tps,
            "write_latency": latency(1000, crdt_p99),
            "sync_latency": latency(2000, 5000),
            "convergence_ms": 1.5,
            "staleness": latency(3000, 9000),
            "converged": True,
            "entries_per_replica": 1000,
        },
        "lock": {
            "throughput_ops_per_sec": lock_tps,
            "write_latency": latency(900, lock_p99),
            "entries_total": 1000,
        },
    }


REPORT = {
    "machine": {
        "os": "macos",
        "arch": "aarch64",
        "cpu": "Test CPU",
        "logical_cores": "10",
        "memory_bytes": str(16 * 2**30),
        "rustc_profile": "release",
    },
    "config": {
        "thread_counts": [1, 4],
        "total_ops": 1000,
        "trials": 3,
        "sync_every": 32,
        "warmup": True,
    },
    "points": [
        point(1, 100.0, 200.0, 5_000, 2_000),
        point(4, 400.0, 100.0, 5_000, 50_000),
    ],
}


def test_analysis_finds_crossover_and_extremes():
    analysis = SweepAnalysis.of(REPORT)
    # CRDT first overtakes the lock at 4 threads.
    assert analysis.crossover_threads == 4
    assert analysis.max_throughput_ratio == 4.0
    assert analysis.max_throughput_ratio_threads == 4
    assert analysis.max_tail_ratio == 10.0
    assert analysis.max_tail_ratio_threads == 4
    assert analysis.all_converged


def test_analysis_reports_no_crossover_when_lock_always_wins():
    report = {**REPORT, "points": [point(1, 100.0, 200.0, 5_000, 2_000)]}
    assert SweepAnalysis.of(report).crossover_threads is None


def test_analysis_flags_non_convergence():
    losing = point(4, 400.0, 100.0, 5_000, 50_000)
    losing["crdt"]["converged"] = False
    report = {**REPORT, "points": [losing]}
    analysis = SweepAnalysis.of(report)
    assert not analysis.all_converged
    assert "**NO**" in format_replication_table(report)


def test_tables_render_every_point():
    table = format_sweep_table(REPORT)
    assert table.count("\n") == 3  # header, separator, two rows
    assert "0.50×" in table  # 100/200 at 1 thread
    assert "4.00×" in table  # 400/100 at 4 threads

    replication = format_replication_table(REPORT)
    assert replication.count("\n") == 3
    assert "yes" in replication


def test_sensitivity_table_sorts_by_batch_size():
    reports = [
        {**REPORT, "config": {**REPORT["config"], "sync_every": n}, "points": [REPORT["points"][1]]}
        for n in (128, 1, 32)
    ]
    rows = format_sensitivity_table(reports).splitlines()[2:]
    assert [row.split("|")[1].strip() for row in rows] == ["1", "32", "128"]


def test_missing_staleness_renders_as_dash():
    solo = point(1, 100.0, 200.0, 5_000, 2_000)
    solo["crdt"]["staleness"] = None
    report = {**REPORT, "points": [solo]}
    assert "— | — | —" in format_replication_table(report)
