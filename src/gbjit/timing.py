"""Per-memory-access timing.

Every CPU memory access takes one machine cycle (4 clock ticks), and the timer,
PPU and APU keep running between accesses. Rather than advancing them after
every access, the CPU only counts: ``ELAPSED`` is how many cycles the current
instruction has consumed so far, ``SYNCED`` how many of those the peripherals
have already been given. A read or write brings the peripherals up to date
*only* when it touches the I/O range (timer, interrupt flags, LCD, audio...),
which is the only place the exact cycle can be observed. Every other access
costs one add.

Each access happens at the *start* of its machine cycle, after the cycles of
all earlier accesses in the same instruction have been delivered.
"""

from __future__ import annotations

from ._jit import jit, jit_inline
from .apu import apu_step
from .mmu import rb, wb
from .ppu import (
    oam_read_blocked,
    oam_write_blocked,
    ppu_step,
    vram_read_blocked,
    vram_write_blocked,
)
from .state import ELAPSED, SPEED, SYNCED
from .timer import timer_step


@jit_inline
def deliver(m, s, cycles):
    """Advance every peripheral by ``cycles`` T-cycles."""
    if cycles > 0:
        timer_step(m, s, cycles)
        slow = cycles >> int(s[SPEED])  # in double speed the PPU and APU run at half the CPU rate
        ppu_step(m, s, slow)
        apu_step(m, s, slow)


@jit
def sync_now(m, s):
    """Give the peripherals the cycles consumed so far in this instruction."""
    n = s[ELAPSED] - s[SYNCED]
    if n > 0:
        s[SYNCED] = s[ELAPSED]
        deliver(m, s, n)


@jit_inline
def cread(m, rom, ram, s, a):
    """CPU read: one machine cycle."""
    blocked = False
    if a >= 0x8000:
        if a < 0xA000:
            sync_now(m, s)
            blocked = vram_read_blocked(m, s)
        elif a >= 0xFE00:
            if a < 0xFEA0:
                sync_now(m, s)
                blocked = oam_read_blocked(m, s)
            elif a < 0xFF80:
                sync_now(m, s)
    v = 0xFF if blocked else rb(m, rom, ram, s, a)
    s[ELAPSED] += 4
    return v


@jit_inline
def cwrite(m, rom, ram, s, a, v):
    """CPU write: one machine cycle."""
    blocked = False
    if a >= 0x8000:
        if a < 0xA000:
            sync_now(m, s)
            blocked = vram_write_blocked(m, s)
        elif a >= 0xFE00:
            if a < 0xFEA0:
                sync_now(m, s)
                blocked = oam_write_blocked(m, s)
            elif a < 0xFF80:
                sync_now(m, s)
    if not blocked:
        wb(m, rom, ram, s, a, v)
    s[ELAPSED] += 4


@jit_inline
def tick(s):
    """An internal machine cycle with no bus access."""
    s[ELAPSED] += 4


@jit_inline
def finish(m, s, cycles):
    """End of instruction: deliver whatever has not been delivered yet."""
    n = cycles - s[SYNCED]
    s[ELAPSED] = 0
    s[SYNCED] = 0
    deliver(m, s, n)
