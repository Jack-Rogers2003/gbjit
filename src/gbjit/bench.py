"""Throughput measurement shared by ``gbjit bench`` and ``benchmarks/bench.py``."""

from __future__ import annotations

import json
import time

from .emulator import GameBoy
from .romtools import build_workload_rom
from .state import CYCLES_PER_FRAME


def measure(rom: bytes | None = None, frames: int = 600) -> dict[str, float]:
    """Time ``frames`` frames, excluding compilation (a short warm-up runs first)."""
    gb = GameBoy(rom if rom is not None else build_workload_rom())
    gb.run_frames(2)  # triggers / loads compilation
    start_cycles = gb.cycles
    t0 = time.perf_counter()
    gb.run_frames(frames)
    elapsed = time.perf_counter() - t0
    cycles = gb.cycles - start_cycles
    return {
        "frames": frames,
        "seconds": elapsed,
        "fps": frames / elapsed,
        "mhz": cycles / elapsed / 1e6,
        "realtime_factor": cycles / elapsed / (CYCLES_PER_FRAME * 59.7275),
    }


if __name__ == "__main__":  # used for the pure-Python baseline subprocess
    import argparse
    import pathlib

    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--rom", type=pathlib.Path)
    args = parser.parse_args()
    data = args.rom.read_bytes() if args.rom else None
    print(json.dumps(measure(data, args.frames)))
