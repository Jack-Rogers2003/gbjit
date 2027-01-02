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

import numpy as np
from numpy.typing import NDArray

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
from .state import (
    DIV_COUNTER,
    DMA_ACTIVE,
    DMA_BYTE,
    DMA_PENDING,
    DMA_PENDING_SRC,
    DMA_SRC,
    ELAPSED,
    SERIAL_BITS,
    SERIAL_IN,
    SERIAL_OUT_READY,
    SPEED,
    SYNCED,
)
from .timer import timer_step


@jit_inline
def dma_step(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    cycles: int,
) -> None:
    """Advance OAM DMA by ``cycles`` CPU T-cycles (one byte per 4 T-cycles)."""
    if s[DMA_ACTIVE] == 0 and s[DMA_PENDING] == 0:
        return
    rem = cycles
    while rem >= 4:
        if s[DMA_ACTIVE]:
            idx = int(s[DMA_BYTE])
            src_addr = int(s[DMA_SRC]) + idx
            if src_addr >= 0xFE00:
                src_addr -= 0x2000
            m[0xFE00 + idx] = rb(m, rom, ram, s, src_addr)
            idx += 1
            if idx >= 160:
                s[DMA_ACTIVE] = 0
                s[DMA_BYTE] = 0
            else:
                s[DMA_BYTE] = idx
        if s[DMA_PENDING] > 0:
            p = int(s[DMA_PENDING]) - 4
            s[DMA_PENDING] = p
            if p == 0:
                s[DMA_ACTIVE] = 1
                s[DMA_SRC] = s[DMA_PENDING_SRC]
                s[DMA_BYTE] = 0
        rem -= 4


@jit_inline
def serial_step(m: NDArray[np.uint8], s: NDArray[np.int64], cycles: int) -> None:
    """Advance an active internal-clock serial transfer on falling edges of DIV bit 8."""
    rem = int(s[SERIAL_BITS])
    if rem <= 0:
        return
    old = int(s[DIV_COUNTER])
    edges = ((old + cycles) >> 9) - (old >> 9)
    if edges <= 0:
        return
    rem -= edges
    if rem <= 0:
        s[SERIAL_BITS] = 0
        m[0xFF01] = int(s[SERIAL_IN]) & 0xFF
        s[SERIAL_IN] = 0xFF
        s[SERIAL_OUT_READY] = 1
        m[0xFF02] = int(m[0xFF02]) & 0x7F
        m[0xFF0F] = int(m[0xFF0F]) | 0x08
    else:
        s[SERIAL_BITS] = rem
        m[0xFF01] = ((int(m[0xFF01]) << edges) | ((1 << edges) - 1)) & 0xFF


@jit_inline
def deliver(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    cycles: int,
) -> None:
    """Advance every peripheral by ``cycles`` T-cycles."""
    if cycles > 0:
        dma_step(m, rom, ram, s, cycles)
        serial_step(m, s, cycles)
        timer_step(m, s, cycles)
        slow = cycles >> int(s[SPEED])  # in double speed the PPU and APU run at half the CPU rate
        ppu_step(m, s, slow)
        apu_step(m, s, slow)


@jit
def sync_now(
    m: NDArray[np.uint8], rom: NDArray[np.uint8], ram: NDArray[np.uint8], s: NDArray[np.int64]
) -> None:
    """Give the peripherals the cycles consumed so far in this instruction."""
    n = s[ELAPSED] - s[SYNCED]
    if n > 0:
        s[SYNCED] = s[ELAPSED]
        deliver(m, rom, ram, s, n)


@jit
def cread(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    a: int,
) -> int:
    """CPU read: one machine cycle."""
    blocked = False
    if a >= 0x8000:
        if a < 0xA000:
            sync_now(m, rom, ram, s)
            blocked = vram_read_blocked(m, s)
        elif a >= 0xFE00:
            if a < 0xFEA0:
                sync_now(m, rom, ram, s)
                blocked = bool(s[DMA_ACTIVE]) or oam_read_blocked(m, s)
            elif a < 0xFF80:
                sync_now(m, rom, ram, s)
    v = 0xFF if blocked else rb(m, rom, ram, s, a)
    s[ELAPSED] += 4
    return v


@jit
def cwrite(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    a: int,
    v: int,
) -> None:
    """CPU write: one machine cycle."""
    blocked = False
    if a >= 0x8000:
        if a < 0xA000:
            sync_now(m, rom, ram, s)
            blocked = vram_write_blocked(m, s)
        elif a >= 0xFE00:
            if a < 0xFEA0:
                sync_now(m, rom, ram, s)
                blocked = bool(s[DMA_ACTIVE]) or oam_write_blocked(m, s)
            elif a < 0xFF80:
                sync_now(m, rom, ram, s)
    if not blocked:
        wb(m, rom, ram, s, a, v)
    s[ELAPSED] += 4


@jit_inline
def tick(s: NDArray[np.int64]) -> None:
    """An internal machine cycle with no bus access."""
    s[ELAPSED] += 4


@jit_inline
def finish(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    cycles: int,
) -> None:
    """End of instruction: deliver whatever has not been delivered yet."""
    n = cycles - s[SYNCED]
    s[ELAPSED] = 0
    s[SYNCED] = 0
    deliver(m, rom, ram, s, n)
