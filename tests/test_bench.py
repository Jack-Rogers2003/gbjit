"""Tests for the benchmark runner and LLVM IR inspection helpers."""

from __future__ import annotations

import json
import subprocess
import sys

from gbjit import build_workload_rom
from gbjit.bench import measure


def test_cgb_workload_rom_measures_cleanly() -> None:
    rom = build_workload_rom(cgb_only=True)
    result = measure(rom, frames=4)
    assert result["frames"] == 4
    assert result["fps"] > 0
    assert result["mhz"] > 0


def test_benchmark_script_json_and_llvm_summary() -> None:
    out = subprocess.run(
        [
            sys.executable,
            "benchmarks/bench.py",
            "--all",
            "--frames",
            "4",
            "--baseline-frames",
            "1",
            "--llvm-summary",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    report = json.loads(out)
    assert len(report["workloads"]) == 2
    assert report["llvm"]["ir_lines"] > 100
    assert report["llvm"]["py_object_refs"] == 0
