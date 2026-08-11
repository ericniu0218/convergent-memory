"""Analysis of benchmark result files produced by the `cmem-bench` binary."""

from .report import (
    SweepAnalysis,
    format_machine,
    format_sensitivity_table,
    format_sweep_table,
    load,
)

__all__ = [
    "SweepAnalysis",
    "format_machine",
    "format_sensitivity_table",
    "format_sweep_table",
    "load",
]
