"""Benchmark the compiled core against the same source run as plain Python.

    python benchmarks/bench.py                  # synthetic DMG + CGB workloads
    python benchmarks/bench.py --rom path.gb    # any ROM you own
    python benchmarks/bench.py --threads 4      # parallel-session scaling
    python benchmarks/bench.py --llvm-summary   # inspect compiled LLVM IR

The pure-Python baseline is the *identical* code with ``NUMBA_DISABLE_JIT=1``,
so the speed-up is attributable to compilation alone.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TypedDict, cast

from gbjit import GameBoy, build_workload_rom
from gbjit.bench import Measurement, measure
from gbjit.state import CYCLES_PER_FRAME


class LlvmSummary(TypedDict):
    signature: str
    ir_lines: int
    py_object_refs: int
    inlined_helpers: list[str]


class WorkerOutput(Measurement, total=False):
    llvm: LlvmSummary


class Workload(TypedDict):
    label: str
    python: Measurement
    numba: Measurement
    speedup: float


class BenchmarkReport(TypedDict, total=False):
    workloads: list[Workload]
    cold_compile_s: float
    warm_compile_s: float
    threads: list[tuple[int, float]]
    llvm: LlvmSummary


def run_subprocess(
    frames: int,
    rom: Path | None,
    *,
    cgb: bool = False,
    llvm_summary: bool = False,
    env: dict[str, str] | None = None,
) -> tuple[WorkerOutput, float]:
    cmd = [sys.executable, "-m", "gbjit.bench", "--frames", str(frames)]
    if rom:
        cmd += ["--rom", str(rom)]
    elif cgb:
        cmd += ["--cgb"]
    if llvm_summary:
        cmd += ["--llvm-summary"]
    t0 = time.perf_counter()
    out = subprocess.run(
        cmd, env={**os.environ, **(env or {})}, capture_output=True, text=True, check=True
    ).stdout
    result = cast(WorkerOutput, json.loads(out.strip().splitlines()[-1]))
    return result, time.perf_counter() - t0


def compile_times(*, llvm_summary: bool = False) -> tuple[float, float, LlvmSummary | None]:
    """Wall time of a first run (empty cache) and a second run (cached)."""
    with tempfile.TemporaryDirectory() as cache:
        env = {"NUMBA_CACHE_DIR": cache}
        cold_data, cold = run_subprocess(1, None, llvm_summary=llvm_summary, env=env)
        _, warm = run_subprocess(1, None, env=env)
    return cold, warm, cold_data.get("llvm")


def thread_scaling(max_threads: int, frames: int, *, cgb: bool = False) -> list[tuple[int, float]]:
    rom = build_workload_rom(cgb_only=cgb)
    results = []
    for n in sorted({1, 2, max_threads}):
        machines = [GameBoy(rom) for _ in range(n)]
        for gb in machines:
            gb.run_frames(2)
        threads = [threading.Thread(target=gb.run_frames, args=(frames,)) for gb in machines]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        results.append((n, n * frames / (time.perf_counter() - t0)))
    return results


def benchmark_target(
    label: str,
    rom_path: Path | None,
    *,
    cgb: bool,
    frames: int,
    baseline_frames: int,
) -> Workload:
    data = rom_path.read_bytes() if rom_path else build_workload_rom(cgb_only=cgb)
    fast = measure(data, frames)
    slow, _ = run_subprocess(baseline_frames, rom_path, cgb=cgb, env={"NUMBA_DISABLE_JIT": "1"})
    return {
        "label": label,
        "python": slow,
        "numba": fast,
        "speedup": fast["fps"] / slow["fps"],
    }


def format_markdown(report: BenchmarkReport) -> str:
    lines = ["## gbjit Benchmark Report\n"]
    lines.append("| Workload | Mode | Frames/s | Emulated MHz | x real-time |")
    lines.append("|---|---|---:|---:|---:|")
    for entry in report["workloads"]:
        slow = entry["python"]
        fast = entry["numba"]
        lines.append(
            f"| {entry['label']} | Pure Python (`NUMBA_DISABLE_JIT=1`) "
            f"| {slow['fps']:.2f} | {slow['mhz']:.3f} | {slow['realtime_factor']:.3f}x |"
        )
        lines.append(
            f"| {entry['label']} | Compiled (Numba) "
            f"| {fast['fps']:.0f} | {fast['mhz']:.1f} | {fast['realtime_factor']:.1f}x |"
        )
    lines.append("")
    for entry in report["workloads"]:
        lines.append(f"- **{entry['label']} speed-up**: {entry['speedup']:.1f}x")
    lines.append(
        f"- **Compile time**: cold `{report['cold_compile_s']:.1f}s` | "
        f"cached `{report['warm_compile_s']:.1f}s`"
    )
    lines.append(f"- *(1x real-time = {CYCLES_PER_FRAME * 59.7275 / 1e6:.2f} MHz)*")

    if report.get("threads"):
        lines.extend(["\n| Parallel sessions | Aggregate frames/s |", "|---:|---:|"])
        for n, fps in report["threads"]:
            lines.append(f"| {n} | {fps:.0f} |")

    if report.get("llvm"):
        llvm = report["llvm"]
        inlined = ", ".join(f"`{h}`" for h in llvm["inlined_helpers"])
        lines.extend(
            [
                "\n### LLVM IR Inspection (`core.run_frames`)",
                f"- **IR lines**: {llvm['ir_lines']}",
                f"- **Python C-API / `PyObject` references in hot loop**: {llvm['py_object_refs']}",
                f"- **Inlined bus/timing helpers**: {inlined}",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path)
    parser.add_argument("--cgb", action="store_true", help="benchmark CGB synthetic workload")
    parser.add_argument("--all", action="store_true", help="benchmark both DMG and CGB workloads")
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--baseline-frames", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0, help="also measure N parallel sessions")
    parser.add_argument("--llvm-summary", action="store_true", help="inspect compiled LLVM IR")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()

    workloads: list[Workload] = []
    if args.rom:
        workloads.append(
            benchmark_target(
                str(args.rom),
                args.rom,
                cgb=False,
                frames=args.frames,
                baseline_frames=args.baseline_frames,
            )
        )
    elif args.all or not args.cgb:
        workloads.append(
            benchmark_target(
                "DMG (synthetic ALU/RAM, LCD on)",
                None,
                cgb=False,
                frames=args.frames,
                baseline_frames=args.baseline_frames,
            )
        )
    if (args.all or args.cgb) and not args.rom:
        workloads.append(
            benchmark_target(
                "CGB (synthetic ALU/RAM, LCD on)",
                None,
                cgb=True,
                frames=args.frames,
                baseline_frames=args.baseline_frames,
            )
        )

    cold, warm, llvm = compile_times(llvm_summary=args.llvm_summary)
    report: BenchmarkReport = {
        "workloads": workloads,
        "cold_compile_s": cold,
        "warm_compile_s": warm,
    }
    if args.threads > 1:
        report["threads"] = thread_scaling(args.threads, args.frames, cgb=args.cgb)
    if llvm is not None:
        report["llvm"] = llvm

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown(report))


if __name__ == "__main__":
    main()
