"""The compiled emulation loops.

Everything inside :func:`run_frame` / :func:`run_frames` executes as native
code: the Python interpreter is entered once per frame (interactive play) or
once per *batch* of frames (headless runs, benchmarks).

The public entry points take array *handles* (raw addresses, see
:mod:`gbjit._views`); the ``_`` variants take real arrays and are what the
rest of the core calls.
"""

from __future__ import annotations

from ._jit import jit
from ._views import i64_view, u8_view
from .apu import apu_step
from .cpu import cpu_step
from .ppu import ppu_step
from .state import CYCLES, CYCLES_PER_FRAME, FRAME_READY, MEM_SIZE, SCREEN_H, SCREEN_W, STATE_SIZE
from .timer import timer_step

FB_SIZE = SCREEN_W * SCREEN_H


@jit
def step(m, rom, ram, s, fb):
    """Run one instruction and advance the timer and PPU by its duration."""
    cycles = cpu_step(m, rom, ram, s)
    timer_step(m, s, cycles)
    ppu_step(m, s, fb, cycles)
    apu_step(m, s, cycles)
    s[CYCLES] += cycles
    return cycles


@jit
def _run_frame(m, rom, ram, s, fb):
    s[FRAME_READY] = 0
    budget = CYCLES_PER_FRAME + 456
    done = 0
    while s[FRAME_READY] == 0 and done < budget:
        done += step(m, rom, ram, s, fb)
    return done


@jit
def run_frame(hm, hrom, hram, hs, hfb, rom_n, ram_n):
    """Emulate until the next VBlank (or one frame's worth of cycles when the
    LCD is off). Returns the number of T-cycles executed."""
    m = u8_view(hm, MEM_SIZE)
    rom = u8_view(hrom, rom_n)
    ram = u8_view(hram, ram_n)
    s = i64_view(hs, STATE_SIZE)
    fb = u8_view(hfb, FB_SIZE)
    return _run_frame(m, rom, ram, s, fb)


@jit
def run_frames(hm, hrom, hram, hs, hfb, rom_n, ram_n, n):
    """Run ``n`` frames back-to-back without returning to Python."""
    m = u8_view(hm, MEM_SIZE)
    rom = u8_view(hrom, rom_n)
    ram = u8_view(hram, ram_n)
    s = i64_view(hs, STATE_SIZE)
    fb = u8_view(hfb, FB_SIZE)
    total = 0
    for _ in range(n):
        total += _run_frame(m, rom, ram, s, fb)
    return total


@jit
def run_instructions(hm, hrom, hram, hs, hfb, rom_n, ram_n, n):
    """Run ``n`` instructions (used by unit tests)."""
    m = u8_view(hm, MEM_SIZE)
    rom = u8_view(hrom, rom_n)
    ram = u8_view(hram, ram_n)
    s = i64_view(hs, STATE_SIZE)
    fb = u8_view(hfb, FB_SIZE)
    total = 0
    for _ in range(n):
        total += step(m, rom, ram, s, fb)
    return total
