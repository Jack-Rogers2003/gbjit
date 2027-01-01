"""Throughput measurement shared by ``gbjit bench`` and ``benchmarks/bench.py``."""

from __future__ import annotations

import json
import time
from typing import TypedDict

from .emulator import GameBoy
from .romtools import build_workload_rom
from .state import CYCLES_PER_FRAME


class Measurement(TypedDict):
    frames: int
    seconds: float
    fps: float
    mhz: float
    realtime_factor: float


def measure(rom: bytes | None = None, frames: int = 600) -> Measurement:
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

    from . import core

    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--rom", type=pathlib.Path)
    parser.add_argument("--cgb", action="store_true")
    parser.add_argument("--llvm-summary", action="store_true")
    args = parser.parse_args()
    data = args.rom.read_bytes() if args.rom else build_workload_rom(cgb_only=args.cgb)
    result: dict[str, object] = dict(measure(data, args.frames))
    if args.llvm_summary:
        ir_map = core.run_frames.inspect_llvm()
        sig, ir = next(iter(ir_map.items()))
        lines = ir.splitlines()
        in_native = False
        py_calls = 0
        for line in lines:
            if line.startswith("define "):
                in_native = "cpython" not in line and "cfunc" not in line
            elif line.startswith("}"):
                in_native = False
            elif in_native and ("PyObject" in line or ("call " in line and "@Py" in line)):
                py_calls += 1
        result["llvm"] = {
            "signature": str(sig),
            "ir_lines": len(lines),
            "py_object_refs": py_calls,
            "inlined_helpers": ["cread", "cwrite", "rb", "tick", "deliver", "finish", "ppu_step"],
        }
    print(json.dumps(result))
