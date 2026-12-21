"""DIV / TIMA timer.

Instead of ticking once per T-cycle, the timer is advanced lazily: after every
CPU instruction we know how many cycles elapsed and compute how many times the
selected bit of the 16-bit internal counter fell from 1 to 0 with two shifts.
"""

from __future__ import annotations

from ._jit import i64, jit
from .state import DIV_COUNTER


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
def tima_increment(m, s):
    v = i64(m[0xFF05]) + 1
    if v > 0xFF:
        m[0xFF05] = m[0xFF06]  # reload from TMA
        m[0xFF0F] = i64(m[0xFF0F]) | 0x04  # timer interrupt
    else:
        m[0xFF05] = v


@jit
def timer_step(m, s, cycles):
    old = int(s[DIV_COUNTER])
    new = old + cycles
    s[DIV_COUNTER] = new & 0xFFFF
    tac = i64(m[0xFF07])
    if tac & 4:
        shift = tac_shift(tac)
        ticks = (new >> shift) - (old >> shift)
        while ticks > 0:
            tima_increment(m, s)
            ticks -= 1


@jit
def div_reset(m, s):
    """Writing DIV zeroes the counter; that can itself be a falling edge."""
    tac = i64(m[0xFF07])
    if tac & 4:
        shift = tac_shift(tac)
        if (int(s[DIV_COUNTER]) >> shift) & 1:
            tima_increment(m, s)
    s[DIV_COUNTER] = 0
