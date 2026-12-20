"""Benchmark the compiled core against the same source run as plain Python.

    python benchmarks/bench.py                  # synthetic workload ROM
    python benchmarks/bench.py --rom path.gb    # any ROM you own
    python benchmarks/bench.py --threads 4      # parallel-session scaling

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

from gbjit import GameBoy, build_workload_rom
from gbjit.bench import measure
from gbjit.state import CYCLES_PER_FRAME


def run_subprocess(frames: int, rom: Path | None, **env: str) -> tuple[dict[str, float], float]:
    cmd = [sys.executable, "-m", "gbjit.bench", "--frames", str(frames)]
    if rom:
        cmd += ["--rom", str(rom)]
    t0 = time.perf_counter()
    out = subprocess.run(
        cmd, env={**os.environ, **env}, capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out.strip().splitlines()[-1]), time.perf_counter() - t0


def compile_times() -> tuple[float, float]:
    """Wall time of a first run (empty cache) and a second run (cached)."""
    with tempfile.TemporaryDirectory() as cache:
        env = {"NUMBA_CACHE_DIR": cache}
        _, cold = run_subprocess(1, None, **env)
        _, warm = run_subprocess(1, None, **env)
    return cold, warm


def thread_scaling(max_threads: int, frames: int) -> list[tuple[int, float]]:
    rom = build_workload_rom()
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path)
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--baseline-frames", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0, help="also measure N parallel sessions")
    args = parser.parse_args()

    data = args.rom.read_bytes() if args.rom else None
    fast = measure(data, args.frames)
    slow, _ = run_subprocess(args.baseline_frames, args.rom, NUMBA_DISABLE_JIT="1")
    cold, warm = compile_times()

    print(f"\nWorkload: {args.rom or 'synthetic ALU/memory loop (LCD on)'}\n")
    print("| Mode | Frames/s | Emulated MHz | x real-time |")
    print("|---|---:|---:|---:|")
    print(
        f"| Pure Python (`NUMBA_DISABLE_JIT=1`) | {slow['fps']:.2f} | {slow['mhz']:.3f} "
        f"| {slow['realtime_factor']:.3f}x |"
    )
    print(
        f"| Compiled (numba) | {fast['fps']:.0f} | {fast['mhz']:.1f} "
        f"| {fast['realtime_factor']:.1f}x |"
    )
    print(f"\nSpeed-up: {fast['fps'] / slow['fps']:.0f}x")
    print(f"First run (compile): {cold:.1f}s  |  cached run: {warm:.1f}s")
    print(f"(1x real-time = {CYCLES_PER_FRAME * 59.7275 / 1e6:.2f} MHz)")

    if args.threads > 1:
        print("\n| Parallel sessions | Aggregate frames/s |")
        print("|---:|---:|")
        for n, fps in thread_scaling(args.threads, args.frames):
            print(f"| {n} | {fps:.0f} |")


if __name__ == "__main__":
    main()
