"""Runner for Mooneye-style test ROMs.

These ROMs report their verdict through the CPU registers and then execute
``LD B,B`` as a software breakpoint and idle: B,C,D,E,H,L = 3,5,8,13,21,34
means pass, and all six equal to 0x42 means fail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .emulator import GameBoy

PASS_REGS = (3, 5, 8, 13, 21, 34)
FAIL_REGS = (0x42,) * 6

Verdict = Literal["passed", "failed", "timeout"]


@dataclass(frozen=True)
class MooneyeResult:
    verdict: Verdict
    frames: int


def run_mooneye(rom: bytes, *, max_frames: int = 1200) -> MooneyeResult:
    gb = GameBoy(rom)
    for _ in range(max_frames):
        gb.run_frame()
        # After the breakpoint the ROM idles with the verdict left in the registers.
        regs = tuple(gb.reg(r) for r in "BCDEHL")
        if regs == PASS_REGS:
            return MooneyeResult("passed", gb.frames)
        if regs == FAIL_REGS:
            return MooneyeResult("failed", gb.frames)
    return MooneyeResult("timeout", gb.frames)
