"""The compiled emulation loops.

Everything inside :func:`run_frame` / :func:`run_frames` executes as native
code: the Python interpreter is entered once per frame (interactive play) or
once per *batch* of frames (headless runs, benchmarks).

The public entry points take array *handles* (raw addresses, see
:mod:`gbjit._views`); the ``_`` variants take real arrays and are what the
rest of the core calls.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._jit import jit
from ._views import i64_view, u8_view
from .cpu import cpu_step
from .mmu import hdma_step
from .state import CYCLES, CYCLES_PER_FRAME, FRAME_READY, HDMA_PENDING, MEM_SIZE, SPEED, STATE_SIZE


@jit
def step(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
) -> int:
    """Run one instruction. The timer, PPU and APU advance as it executes."""
    cycles = cpu_step(m, rom, ram, s)
    if s[HDMA_PENDING]:
        hdma_step(m, rom, ram, s)
    s[CYCLES] += cycles
    return cycles


@jit
def _run_frame(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
) -> int:
    s[FRAME_READY] = 0
    budget = (CYCLES_PER_FRAME + 456) << int(s[SPEED])
    done = 0
    while s[FRAME_READY] == 0 and done < budget:
        done += step(m, rom, ram, s)
    return done


@jit
def run_frame(
    hm: int | NDArray[np.uint8],
    hrom: int | NDArray[np.uint8],
    hram: int | NDArray[np.uint8],
    hs: int | NDArray[np.int64],
    rom_n: int,
    ram_n: int,
) -> int:
    """Emulate until the next VBlank (or one frame's worth of cycles when the
    LCD is off). Returns the number of T-cycles executed."""
    m = u8_view(hm, MEM_SIZE)
    rom = u8_view(hrom, rom_n)
    ram = u8_view(hram, ram_n)
    s = i64_view(hs, STATE_SIZE)
    return _run_frame(m, rom, ram, s)


@jit
def run_frames(
    hm: int | NDArray[np.uint8],
    hrom: int | NDArray[np.uint8],
    hram: int | NDArray[np.uint8],
    hs: int | NDArray[np.int64],
    rom_n: int,
    ram_n: int,
    n: int,
) -> int:
    """Run ``n`` frames back-to-back without returning to Python."""
    m = u8_view(hm, MEM_SIZE)
    rom = u8_view(hrom, rom_n)
    ram = u8_view(hram, ram_n)
    s = i64_view(hs, STATE_SIZE)
    total = 0
    for _ in range(n):
        total += _run_frame(m, rom, ram, s)
    return total


@jit
def run_instructions(
    hm: int | NDArray[np.uint8],
    hrom: int | NDArray[np.uint8],
    hram: int | NDArray[np.uint8],
    hs: int | NDArray[np.int64],
    rom_n: int,
    ram_n: int,
    n: int,
) -> int:
    """Run ``n`` instructions (used by unit tests)."""
    m = u8_view(hm, MEM_SIZE)
    rom = u8_view(hrom, rom_n)
    ram = u8_view(hram, ram_n)
    s = i64_view(hs, STATE_SIZE)
    total = 0
    for _ in range(n):
        total += step(m, rom, ram, s)
    return total
