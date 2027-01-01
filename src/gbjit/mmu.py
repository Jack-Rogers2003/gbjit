"""Memory bus: address decoding, MBC bank switching and I/O registers.

``rb``/``wb`` are the only functions the CPU uses to touch memory. ROM banking
is resolved ahead of time: whenever a banking register is written,
:func:`mbc_update` recomputes plain byte offsets (``ROM0_OFF``, ``ROM1_OFF``,
``RAM_OFF``) so a ROM read is a single add and a load, with no per-read bank
arithmetic.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._jit import i64, jit, jit_inline
from .apu import apu_read, apu_write, wave_ram_write
from .ppu import lcd_off, lcd_on, update_stat
from .rtc import rtc_latch, rtc_read, rtc_write
from .state import (
    BCPS,
    BGP_PAL_BASE,
    CGB,
    DIV_COUNTER,
    DMA_PENDING,
    DMA_PENDING_SRC,
    HDMA_ACTIVE,
    HDMA_DST,
    HDMA_PENDING,
    HDMA_REM,
    HDMA_SRC,
    JOY,
    MBC_B1,
    MBC_B2,
    MBC_KIND,
    MBC_MODE,
    OBP_PAL_BASE,
    OCPS,
    RAM_ENABLE,
    RAM_OFF,
    RAM_SIZE,
    ROM0_OFF,
    ROM1_OFF,
    ROM_BANKS,
    RTC_PRESENT,
    RTC_SEL,
    SERIAL_BASE,
    SERIAL_BITS,
    SERIAL_CAP,
    SERIAL_LEN,
    SPEED,
    SPEED_ARMED,
    SVBK,
    VBK,
    VRAM1_BASE,
    WRAM_EXTRA_BASE,
)
from .timer import div_reset, tac_write, tima_write, tma_write


@jit
def mbc_update(s: NDArray[np.int64]) -> None:
    """Recompute bank offsets after any banking-register write."""
    kind = int(s[MBC_KIND])
    banks = int(s[ROM_BANKS])
    b1 = int(s[MBC_B1])
    b2 = int(s[MBC_B2])
    rom0 = 0
    rom1 = 0x4000
    ram_bank = 0
    rtc_sel = -1
    if kind == 1:
        rom1 = (((b2 << 5) | b1) % banks) * 0x4000
        if s[MBC_MODE]:
            rom0 = ((b2 << 5) % banks) * 0x4000
            ram_bank = b2
    elif kind == 2:
        rom1 = (b1 % banks) * 0x4000
    elif kind == 3:
        rom1 = (b1 % banks) * 0x4000
        if b2 <= 3:
            ram_bank = b2
        else:
            ram_bank = -1
            if 8 <= b2 <= 12:
                rtc_sel = b2 - 8
    elif kind == 5:
        rom1 = (b1 % banks) * 0x4000
        ram_bank = b2
    s[ROM0_OFF] = rom0
    s[ROM1_OFF] = rom1
    s[RTC_SEL] = rtc_sel
    size = int(s[RAM_SIZE])
    if rtc_sel >= 0 and s[RAM_ENABLE] and s[RTC_PRESENT]:
        s[RAM_OFF] = -2  # sentinel: $A000-$BFFF currently maps an RTC register
    elif (not s[RAM_ENABLE]) or size == 0 or ram_bank < 0:
        s[RAM_OFF] = -1
    else:
        s[RAM_OFF] = (ram_bank * 0x2000) % size


@jit
def mbc_write(s: NDArray[np.int64], a: int, v: int) -> None:
    kind = int(s[MBC_KIND])
    if kind == 0:
        return
    if kind == 2:
        if a < 0x4000:
            if a & 0x0100:
                b = v & 0x0F
                s[MBC_B1] = b if b != 0 else 1
            else:
                s[RAM_ENABLE] = 1 if (v & 0x0F) == 0x0A else 0
    elif a < 0x2000:
        s[RAM_ENABLE] = 1 if (v & 0x0F) == 0x0A else 0
    elif kind == 1:
        if a < 0x4000:
            b = v & 0x1F
            s[MBC_B1] = b if b != 0 else 1
        elif a < 0x6000:
            s[MBC_B2] = v & 3
        else:
            s[MBC_MODE] = v & 1
    elif kind == 3:
        if a < 0x4000:
            b = v & 0x7F
            s[MBC_B1] = b if b != 0 else 1
        elif a < 0x6000:
            s[MBC_B2] = v & 0x0F
        elif s[RTC_PRESENT]:
            rtc_latch(s, v)
    elif kind == 5:
        if a < 0x3000:
            s[MBC_B1] = (int(s[MBC_B1]) & 0x100) | v
        elif a < 0x4000:
            s[MBC_B1] = (int(s[MBC_B1]) & 0xFF) | ((v & 1) << 8)
        elif a < 0x6000:
            s[MBC_B2] = v & 0x0F
    mbc_update(s)


@jit
def io_read(m: NDArray[np.uint8], s: NDArray[np.int64], a: int) -> int:
    if a == 0xFF00:
        sel = i64(m[0xFF00]) & 0x30
        joy = int(s[JOY])
        low = 0x0F
        if (sel & 0x10) == 0:
            low &= ~(joy & 0x0F)
        if (sel & 0x20) == 0:
            low &= ~((joy >> 4) & 0x0F)
        return 0xC0 | sel | (low & 0x0F)
    if a == 0xFF02:
        return i64(m[0xFF02]) | 0x7E
    if a == 0xFF03 or (0xFF08 <= a <= 0xFF0E):
        return 0xFF
    if a == 0xFF04:
        return (int(s[DIV_COUNTER]) >> 8) & 0xFF
    if a == 0xFF07:
        return i64(m[0xFF07]) | 0xF8
    if a == 0xFF0F:
        return i64(m[0xFF0F]) | 0xE0
    if 0xFF10 <= a < 0xFF40:
        return apu_read(m, s, a)
    if a == 0xFF41:
        return i64(m[0xFF41]) | 0x80
    if a >= 0xFF4C:
        if not s[CGB]:
            return 0xFF
        if a == 0xFF4D:
            return 0x7E | (int(s[SPEED]) << 7) | int(s[SPEED_ARMED])
        if a == 0xFF4F:
            return 0xFE | int(s[VBK])
        if a == 0xFF55:
            if s[HDMA_ACTIVE]:
                return (int(s[HDMA_REM]) - 1) & 0x7F
            return 0xFF
        if a == 0xFF68:
            return int(s[BCPS]) | 0x40
        if a == 0xFF69:
            return i64(m[BGP_PAL_BASE + (int(s[BCPS]) & 0x3F)])
        if a == 0xFF6A:
            return int(s[OCPS]) | 0x40
        if a == 0xFF6B:
            return i64(m[OBP_PAL_BASE + (int(s[OCPS]) & 0x3F)])
        if a == 0xFF6C:
            return (i64(m[0xFF6C]) & 1) | 0xFE
        if a == 0xFF70:
            return 0xF8 | int(s[SVBK])
        return 0xFF
    return i64(m[a])


@jit_inline
def _wram_read(m: NDArray[np.uint8], s: NDArray[np.int64], a: int) -> int:
    bank = int(s[SVBK])
    if bank >= 2:
        return i64(m[WRAM_EXTRA_BASE + (bank - 2) * 0x1000 + (a - 0xD000)])
    return i64(m[a])


@jit_inline
def _wram_write(m: NDArray[np.uint8], s: NDArray[np.int64], a: int, v: int) -> None:
    bank = int(s[SVBK])
    if bank >= 2:
        m[WRAM_EXTRA_BASE + (bank - 2) * 0x1000 + (a - 0xD000)] = v
    else:
        m[a] = v


@jit_inline
def rb(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    a: int,
) -> int:
    if a < 0x4000:
        return i64(rom[int(s[ROM0_OFF]) + a])
    if a < 0x8000:
        return i64(rom[int(s[ROM1_OFF]) + a - 0x4000])
    if a < 0xA000:
        if s[VBK]:
            return i64(m[VRAM1_BASE + (a - 0x8000)])
        return i64(m[a])
    if a < 0xC000:
        off = int(s[RAM_OFF])
        if off < 0:
            return rtc_read(s) if off == -2 else 0xFF
        val = i64(ram[(off + a - 0xA000) % int(s[RAM_SIZE])])
        return (val | 0xF0) if s[MBC_KIND] == 2 else val
    if a < 0xD000:
        return i64(m[a])
    if a < 0xE000:
        return _wram_read(m, s, a)
    if a < 0xF000:
        return i64(m[a - 0x2000])
    if a < 0xFE00:
        return _wram_read(m, s, a - 0x2000)
    if a < 0xFEA0:
        return i64(m[a])
    if a < 0xFF00:
        return 0xFF
    if a < 0xFF80:
        return io_read(m, s, a)
    return i64(m[a])


@jit
def _hdma_copy_block(
    m: NDArray[np.uint8], rom: NDArray[np.uint8], ram: NDArray[np.uint8], s: NDArray[np.int64]
) -> None:
    src = int(s[HDMA_SRC]) & 0xFFFF
    dst = 0x8000 | (int(s[HDMA_DST]) & 0x1FF0)
    vbk = int(s[VBK])
    for i in range(16):
        val = rb(m, rom, ram, s, (src + i) & 0xFFFF)
        da = dst + i
        if vbk:
            m[VRAM1_BASE + (da - 0x8000)] = val
        else:
            m[da] = val
    s[HDMA_SRC] = (src + 16) & 0xFFFF
    s[HDMA_DST] = 0x8000 | ((dst + 16) & 0x1FFF)


@jit
def hdma_step(
    m: NDArray[np.uint8], rom: NDArray[np.uint8], ram: NDArray[np.uint8], s: NDArray[np.int64]
) -> None:
    s[HDMA_PENDING] = 0
    if not s[HDMA_ACTIVE]:
        return
    _hdma_copy_block(m, rom, ram, s)
    rem = int(s[HDMA_REM]) - 1
    s[HDMA_REM] = rem
    if rem <= 0:
        s[HDMA_ACTIVE] = 0
        s[HDMA_REM] = 0


@jit
def io_write(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    a: int,
    v: int,
) -> None:
    if a == 0xFF00:
        m[a] = v & 0x30
    elif a == 0xFF02:
        if (v & 0x81) == 0x81:
            n = int(s[SERIAL_LEN])
            if n < SERIAL_CAP:
                m[SERIAL_BASE + n] = m[0xFF01]
                s[SERIAL_LEN] = n + 1
            m[a] = v | 0x7E
            s[SERIAL_BITS] = 8
        else:
            m[a] = (v & 0x81) | 0x7E
            s[SERIAL_BITS] = 0
    elif a == 0xFF04:
        div_reset(m, s)
    elif a == 0xFF4D:
        if s[CGB]:
            s[SPEED_ARMED] = v & 1
    elif a == 0xFF4F:
        if s[CGB]:
            s[VBK] = v & 1
    elif a == 0xFF51:
        if s[CGB]:
            s[HDMA_SRC] = (int(s[HDMA_SRC]) & 0x00F0) | (v << 8)
    elif a == 0xFF52:
        if s[CGB]:
            s[HDMA_SRC] = (int(s[HDMA_SRC]) & 0xFF00) | (v & 0xF0)
    elif a == 0xFF53:
        if s[CGB]:
            s[HDMA_DST] = (int(s[HDMA_DST]) & 0x00F0) | 0x8000 | ((v & 0x1F) << 8)
    elif a == 0xFF54:
        if s[CGB]:
            s[HDMA_DST] = (int(s[HDMA_DST]) & 0x9F00) | (v & 0xF0)
    elif a == 0xFF55:
        if s[CGB]:
            if s[HDMA_ACTIVE] and (v & 0x80) == 0:
                s[HDMA_ACTIVE] = 0
            elif (v & 0x80) == 0:
                blocks = (v & 0x7F) + 1
                for _ in range(blocks):
                    _hdma_copy_block(m, rom, ram, s)
                s[HDMA_ACTIVE] = 0
                s[HDMA_REM] = 0
            else:
                s[HDMA_ACTIVE] = 1
                s[HDMA_REM] = (v & 0x7F) + 1
    elif a == 0xFF68:
        if s[CGB]:
            s[BCPS] = v & 0xBF
    elif a == 0xFF69:
        if s[CGB]:
            idx = int(s[BCPS]) & 0x3F
            m[BGP_PAL_BASE + idx] = v
            if int(s[BCPS]) & 0x80:
                s[BCPS] = 0x80 | ((idx + 1) & 0x3F)
    elif a == 0xFF6A:
        if s[CGB]:
            s[OCPS] = v & 0xBF
    elif a == 0xFF6B:
        if s[CGB]:
            idx = int(s[OCPS]) & 0x3F
            m[OBP_PAL_BASE + idx] = v
            if int(s[OCPS]) & 0x80:
                s[OCPS] = 0x80 | ((idx + 1) & 0x3F)
    elif a == 0xFF6C:
        if s[CGB]:
            m[0xFF6C] = v & 1
    elif a == 0xFF70:
        if s[CGB]:
            b = v & 7
            s[SVBK] = b if b != 0 else 1
    elif a == 0xFF05:
        tima_write(m, s, v)
    elif a == 0xFF06:
        tma_write(m, s, v)
    elif a == 0xFF07:
        tac_write(m, s, v)
    elif a == 0xFF0F:
        m[a] = v | 0xE0
    elif a == 0xFF40:
        old = i64(m[a])
        m[a] = v
        if (old & 0x80) and not (v & 0x80):
            lcd_off(m, s)
        elif not (old & 0x80) and (v & 0x80):
            lcd_on(m, s)
    elif a == 0xFF41:
        m[a] = (i64(m[a]) & 0x07) | (v & 0x78) | 0x80
        if i64(m[0xFF40]) & 0x80:
            update_stat(m, s)
    elif a == 0xFF44:
        pass  # LY is read-only
    elif a == 0xFF45:
        m[a] = v
        if i64(m[0xFF40]) & 0x80:
            update_stat(m, s)
    elif 0xFF10 <= a <= 0xFF26:
        apu_write(m, s, a, v)
    elif 0xFF30 <= a <= 0xFF3F:
        wave_ram_write(m, s, a, v)
    elif a == 0xFF46:
        m[a] = v
        s[DMA_PENDING] = 8
        s[DMA_PENDING_SRC] = v << 8
    else:
        m[a] = v


@jit
def wb(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    a: int,
    v: int,
) -> None:
    v &= 0xFF
    if a < 0x8000:
        mbc_write(s, a, v)
    elif a < 0xA000:
        if s[VBK]:
            m[VRAM1_BASE + (a - 0x8000)] = v
        else:
            m[a] = v
    elif a < 0xC000:
        off = int(s[RAM_OFF])
        if off >= 0:
            if s[MBC_KIND] == 2:
                v &= 0x0F
            ram[(off + a - 0xA000) % int(s[RAM_SIZE])] = v
        elif off == -2:
            rtc_write(s, v)
    elif a < 0xD000:
        m[a] = v
    elif a < 0xE000:
        _wram_write(m, s, a, v)
    elif a < 0xF000:
        m[a - 0x2000] = v
    elif a < 0xFE00:
        _wram_write(m, s, a - 0x2000, v)
    elif a < 0xFEA0:
        m[a] = v
    elif a < 0xFF00:
        pass
    elif a < 0xFF80:
        io_write(m, rom, ram, s, a, v)
    else:
        m[a] = v
