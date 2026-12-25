"""Memory bus: address decoding, MBC bank switching and I/O registers.

``rb``/``wb`` are the only functions the CPU uses to touch memory. ROM banking
is resolved ahead of time: whenever a banking register is written,
:func:`mbc_update` recomputes plain byte offsets (``ROM0_OFF``, ``ROM1_OFF``,
``RAM_OFF``) so a ROM read is a single add and a load, with no per-read bank
arithmetic.
"""

from __future__ import annotations

from ._jit import i64, jit, jit_inline
from .apu import apu_read, apu_write, wave_ram_write
from .ppu import lcd_off, lcd_on, update_stat
from .rtc import rtc_latch, rtc_read, rtc_write
from .state import (
    CGB,
    DIV_COUNTER,
    JOY,
    MBC_B1,
    MBC_B2,
    MBC_KIND,
    MBC_MODE,
    RAM_ENABLE,
    RAM_OFF,
    RAM_SIZE,
    ROM0_OFF,
    ROM1_OFF,
    ROM_BANKS,
    RTC_PRESENT,
    RTC_SEL,
    SERIAL_BASE,
    SERIAL_CAP,
    SERIAL_LEN,
    SPEED,
    SPEED_ARMED,
)
from .timer import div_reset, tima_write


@jit
def mbc_update(s):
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
def mbc_write(s, a, v):
    kind = int(s[MBC_KIND])
    if kind == 0:
        return
    if a < 0x2000:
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
def io_read(m, s, a):
    if a == 0xFF00:
        sel = i64(m[0xFF00]) & 0x30
        joy = int(s[JOY])
        low = 0x0F
        if (sel & 0x10) == 0:
            low &= ~(joy & 0x0F)
        if (sel & 0x20) == 0:
            low &= ~((joy >> 4) & 0x0F)
        return 0xC0 | sel | (low & 0x0F)
    if a == 0xFF04:
        return (int(s[DIV_COUNTER]) >> 8) & 0xFF
    if a == 0xFF4D:
        if s[CGB]:
            return 0x7E | (int(s[SPEED]) << 7) | int(s[SPEED_ARMED])
        return 0xFF
    if 0xFF10 <= a < 0xFF40:
        return apu_read(m, s, a)
    if a == 0xFF0F:
        return i64(m[0xFF0F]) | 0xE0
    return i64(m[a])


@jit_inline
def rb(m, rom, ram, s, a):
    if a < 0x4000:
        return i64(rom[int(s[ROM0_OFF]) + a])
    if a < 0x8000:
        return i64(rom[int(s[ROM1_OFF]) + a - 0x4000])
    if a < 0xA000:
        return i64(m[a])
    if a < 0xC000:
        off = int(s[RAM_OFF])
        if off < 0:
            return rtc_read(s) if off == -2 else 0xFF
        return i64(ram[(off + a - 0xA000) % int(s[RAM_SIZE])])
    if a < 0xE000:
        return i64(m[a])
    if a < 0xFE00:
        return i64(m[a - 0x2000])
    if a < 0xFEA0:
        return i64(m[a])
    if a < 0xFF00:
        return 0xFF
    if a < 0xFF80:
        return io_read(m, s, a)
    return i64(m[a])


@jit
def io_write(m, rom, ram, s, a, v):
    if a == 0xFF00:
        m[a] = v & 0x30
    elif a == 0xFF02:
        if (v & 0x81) == 0x81:
            n = int(s[SERIAL_LEN])
            if n < SERIAL_CAP:
                m[SERIAL_BASE + n] = m[0xFF01]
                s[SERIAL_LEN] = n + 1
            m[a] = 0x7E  # transfer completes instantly
            m[0xFF0F] = i64(m[0xFF0F]) | 0x08
        else:
            m[a] = (v & 0x81) | 0x7E
    elif a == 0xFF04:
        div_reset(m, s)
    elif a == 0xFF4D:
        if s[CGB]:
            s[SPEED_ARMED] = v & 1
    elif a == 0xFF05:
        tima_write(m, s, v)
    elif a == 0xFF07:
        m[a] = v | 0xF8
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
        src = v << 8
        for i in range(160):  # OAM DMA, performed instantly
            m[0xFE00 + i] = rb(m, rom, ram, s, src + i)
    else:
        m[a] = v


@jit
def wb(m, rom, ram, s, a, v):
    v &= 0xFF
    if a < 0x8000:
        mbc_write(s, a, v)
    elif a < 0xA000:
        m[a] = v
    elif a < 0xC000:
        off = int(s[RAM_OFF])
        if off >= 0:
            ram[(off + a - 0xA000) % int(s[RAM_SIZE])] = v
        elif off == -2:
            rtc_write(s, v)
    elif a < 0xE000:
        m[a] = v
    elif a < 0xFE00:
        m[a - 0x2000] = v
    elif a < 0xFEA0:
        m[a] = v
    elif a < 0xFF00:
        pass
    elif a < 0xFF80:
        io_write(m, rom, ram, s, a, v)
    else:
        m[a] = v
