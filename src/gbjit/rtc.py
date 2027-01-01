"""MBC3 real-time clock.

The clock is driven by *emulated* time (4,194,304 cycles per second), which
keeps it deterministic: headless runs, tests and save states always behave the
same. It is also evaluated lazily. Nothing runs per instruction; the elapsed
cycles since the last sync are folded in only when the game touches an RTC
register or the latch, so the clock costs the hot loop nothing.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._jit import jit
from .state import (
    CYCLES,
    CYCLES_PER_SECOND,
    RTC_ACC,
    RTC_D,
    RTC_FLAGS,
    RTC_H,
    RTC_LAST,
    RTC_LATCH_PREV,
    RTC_LD,
    RTC_LDH,
    RTC_LH,
    RTC_LM,
    RTC_LS,
    RTC_M,
    RTC_S,
    RTC_SEL,
)

HALT = 0x40
CARRY = 0x80


@jit
def rtc_add_seconds(s: NDArray[np.int64], secs: int) -> None:
    """Add ``secs`` seconds, normalising every field and setting the sticky
    carry flag when the 9-bit day counter overflows."""
    total = secs + int(s[RTC_S]) + 60 * (int(s[RTC_M]) + 60 * (int(s[RTC_H]) + 24 * int(s[RTC_D])))
    s[RTC_S] = total % 60
    total //= 60
    s[RTC_M] = total % 60
    total //= 60
    s[RTC_H] = total % 24
    total //= 24
    if total > 511:
        s[RTC_FLAGS] = int(s[RTC_FLAGS]) | CARRY
    s[RTC_D] = total % 512


@jit
def rtc_sync(s: NDArray[np.int64]) -> None:
    """Bring the clock up to date with the emulated cycle counter."""
    now = int(s[CYCLES])
    delta = now - int(s[RTC_LAST])
    s[RTC_LAST] = now
    if (int(s[RTC_FLAGS]) & HALT) or delta <= 0:
        return
    acc = int(s[RTC_ACC]) + delta
    secs = acc // CYCLES_PER_SECOND
    s[RTC_ACC] = acc - secs * CYCLES_PER_SECOND
    if secs > 0:
        rtc_add_seconds(s, secs)


@jit
def rtc_latch(s: NDArray[np.int64], v: int) -> None:
    """Writing 0x00 then 0x01 freezes a snapshot of the clock for reading."""
    prev = int(s[RTC_LATCH_PREV])
    s[RTC_LATCH_PREV] = v
    if prev == 0 and v == 1:
        rtc_sync(s)
        s[RTC_LS] = s[RTC_S]
        s[RTC_LM] = s[RTC_M]
        s[RTC_LH] = s[RTC_H]
        day = int(s[RTC_D])
        s[RTC_LD] = day & 0xFF
        s[RTC_LDH] = ((day >> 8) & 1) | (int(s[RTC_FLAGS]) & (HALT | CARRY))


@jit
def rtc_read(s: NDArray[np.int64]) -> int:
    sel = int(s[RTC_SEL])
    if sel < 0 or sel > 4:
        return 0xFF
    return int(s[RTC_LS + sel])


@jit
def rtc_write(s: NDArray[np.int64], v: int) -> None:
    rtc_sync(s)
    sel = int(s[RTC_SEL])
    if sel == 0:
        s[RTC_S] = v & 0x3F
        s[RTC_ACC] = 0  # writing seconds restarts the sub-second counter
    elif sel == 1:
        s[RTC_M] = v & 0x3F
    elif sel == 2:
        s[RTC_H] = v & 0x1F
    elif sel == 3:
        s[RTC_D] = (int(s[RTC_D]) & 0x100) | v
    elif sel == 4:
        s[RTC_D] = (int(s[RTC_D]) & 0xFF) | ((v & 1) << 8)
        s[RTC_FLAGS] = v & (HALT | CARRY)
