"""DIV / TIMA timer.

Instead of ticking once per T-cycle, the timer is advanced lazily: after every
batch of cycles we know how many times the selected bit of the 16-bit internal
counter fell from 1 to 0 and when, with a couple of shifts.

TIMA overflow is modelled the way the hardware does it: for four cycles TIMA
reads 0, and only then is it reloaded from TMA and the interrupt requested.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._jit import i64, jit
from .state import DIV_COUNTER, TIMA_DELAY, TIMA_RELOADED


@jit
def tac_shift(tac: int) -> int:
    """Bit position of the internal counter that clocks TIMA."""
    sel = tac & 3
    if sel == 0:
        return 10  # 4096 Hz
    if sel == 1:
        return 4  # 262144 Hz
    if sel == 2:
        return 6  # 65536 Hz
    return 8  # 16384 Hz


@jit
def _reload(m: NDArray[np.uint8]) -> None:
    m[0xFF05] = m[0xFF06]
    m[0xFF0F] = i64(m[0xFF0F]) | 0x04  # timer interrupt


@jit
def tima_increment(m: NDArray[np.uint8], s: NDArray[np.int64], remaining: int) -> None:
    """Increment TIMA. ``remaining`` is how many cycles of the current batch
    are left after the increment; it decides whether the 4-cycle overflow
    delay has already elapsed."""
    v = i64(m[0xFF05]) + 1
    if v > 0xFF:
        m[0xFF05] = 0
        if remaining >= 4:
            _reload(m)
            if remaining < 8:
                s[TIMA_RELOADED] = 1
        else:
            s[TIMA_DELAY] = 4 - remaining
    else:
        m[0xFF05] = v


@jit
def timer_step(m: NDArray[np.uint8], s: NDArray[np.int64], cycles: int) -> None:
    s[TIMA_RELOADED] = 0
    old = int(s[DIV_COUNTER])
    new = old + cycles
    s[DIV_COUNTER] = new & 0xFFFF
    delay = int(s[TIMA_DELAY])
    if delay > 0:
        if delay <= cycles:
            s[TIMA_DELAY] = 0
            _reload(m)
            if delay > cycles - 4:
                s[TIMA_RELOADED] = 1
        else:
            s[TIMA_DELAY] = delay - cycles
    tac = i64(m[0xFF07])
    if tac & 4:
        shift = tac_shift(tac)
        ticks = (new >> shift) - (old >> shift)
        k = 1
        while k <= ticks:
            at = (((old >> shift) + k) << shift) - old  # cycle of this edge in the batch
            tima_increment(m, s, cycles - at)
            k += 1


@jit
def div_reset(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    """Writing DIV zeroes the counter; that can itself be a falling edge."""
    tac = i64(m[0xFF07])
    if tac & 4:
        bit = tac_shift(tac) - 1
        if (int(s[DIV_COUNTER]) >> bit) & 1:
            tima_increment(m, s, 0)
    s[DIV_COUNTER] = 0


@jit
def tima_write(m: NDArray[np.uint8], s: NDArray[np.int64], v: int) -> None:
    """A write to TIMA during the reload cycle is ignored; during the delay it cancels."""
    if s[TIMA_RELOADED]:
        return
    s[TIMA_DELAY] = 0
    m[0xFF05] = v


@jit
def tma_write(m: NDArray[np.uint8], s: NDArray[np.int64], v: int) -> None:
    """A write to TMA during the reload cycle also updates TIMA."""
    m[0xFF06] = v
    if s[TIMA_RELOADED]:
        m[0xFF05] = v


@jit
def tac_write(m: NDArray[np.uint8], s: NDArray[np.int64], v: int) -> None:
    """Writing TAC can cause a falling edge on the timer multiplexer."""
    old_tac = i64(m[0xFF07])
    new_tac = v | 0xF8
    m[0xFF07] = new_tac
    div = int(s[DIV_COUNTER])
    old_bit = ((div >> (tac_shift(old_tac) - 1)) & 1) if (old_tac & 4) else 0
    new_bit = ((div >> (tac_shift(new_tac) - 1)) & 1) if (new_tac & 4) else 0
    if old_bit and not new_bit:
        tima_increment(m, s, 0)
