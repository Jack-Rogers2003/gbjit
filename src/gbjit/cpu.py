"""Sharp LR35902 CPU.

Opcodes are decoded *algorithmically* from their bit fields
(``x = op>>6``, ``y = (op>>3)&7``, ``z = op&7``) instead of through a 256-entry
table. The encoding is regular, so a handful of small branches cover the whole
instruction set. That keeps the compiled function compact (good for the
instruction cache and for compile time) and avoids an indirect jump per
instruction.

Timing is instruction-granular: ``cpu_step`` returns the T-cycles the
instruction took and the caller advances the timer and PPU by that amount.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._jit import i64, jit, jit_inline
from .state import (
    CGB,
    DIV_COUNTER,
    HALT_BUG,
    HALTED,
    IME,
    IME_PENDING,
    PC,
    R_A,
    R_F,
    SP,
    SPEED,
    SPEED_ARMED,
)
from .timing import cread, cwrite, finish, tick


@jit_inline
def _rb16(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    a: int,
) -> int:
    return cread(m, rom, ram, s, a) | (cread(m, rom, ram, s, (a + 1) & 0xFFFF) << 8)


@jit_inline
def _push(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    v: int,
) -> None:
    sp = int(s[SP])
    cwrite(m, rom, ram, s, (sp - 1) & 0xFFFF, v >> 8)
    cwrite(m, rom, ram, s, (sp - 2) & 0xFFFF, v & 0xFF)
    s[SP] = (sp - 2) & 0xFFFF


@jit_inline
def _pop(
    m: NDArray[np.uint8], rom: NDArray[np.uint8], ram: NDArray[np.uint8], s: NDArray[np.int64]
) -> int:
    sp = int(s[SP])
    v = _rb16(m, rom, ram, s, sp)
    s[SP] = (sp + 2) & 0xFFFF
    return v


@jit_inline
def _fetch8(
    m: NDArray[np.uint8], rom: NDArray[np.uint8], ram: NDArray[np.uint8], s: NDArray[np.int64]
) -> int:
    pc = int(s[PC])
    s[PC] = (pc + 1) & 0xFFFF
    return cread(m, rom, ram, s, pc)


@jit_inline
def _fetch16(
    m: NDArray[np.uint8], rom: NDArray[np.uint8], ram: NDArray[np.uint8], s: NDArray[np.int64]
) -> int:
    lo = _fetch8(m, rom, ram, s)
    return lo | (_fetch8(m, rom, ram, s) << 8)


@jit_inline
def _get_r(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    r: int,
) -> int:
    if r == 6:
        return cread(m, rom, ram, s, (int(s[4]) << 8) | int(s[5]))
    return int(s[r])


@jit_inline
def _set_r(
    m: NDArray[np.uint8],
    rom: NDArray[np.uint8],
    ram: NDArray[np.uint8],
    s: NDArray[np.int64],
    r: int,
    v: int,
) -> None:
    if r == 6:
        cwrite(m, rom, ram, s, (int(s[4]) << 8) | int(s[5]), v)
    else:
        s[r] = v & 0xFF


@jit_inline
def _get_rp(s: NDArray[np.int64], p: int) -> int:
    if p == 3:
        return int(s[SP])
    return (int(s[2 * p]) << 8) | int(s[2 * p + 1])


@jit_inline
def _set_rp(s: NDArray[np.int64], p: int, v: int) -> None:
    if p == 3:
        s[SP] = v & 0xFFFF
    else:
        s[2 * p] = (v >> 8) & 0xFF
        s[2 * p + 1] = v & 0xFF


@jit_inline
def _cond(s: NDArray[np.int64], cc: int) -> bool:
    f = int(s[R_F])
    if cc == 0:
        return (f & 0x80) == 0
    if cc == 1:
        return (f & 0x80) != 0
    if cc == 2:
        return (f & 0x10) == 0
    return (f & 0x10) != 0


@jit_inline
def _alu(s: NDArray[np.int64], y: int, v: int) -> None:
    a = int(s[R_A])
    carry = (int(s[R_F]) >> 4) & 1
    f = 0
    if y == 0 or y == 1:  # ADD / ADC
        c = carry if y == 1 else 0
        r = a + v + c
        if ((a & 0xF) + (v & 0xF) + c) > 0xF:
            f |= 0x20
        if r > 0xFF:
            f |= 0x10
        r &= 0xFF
        s[R_A] = r
    elif y == 2 or y == 3 or y == 7:  # SUB / SBC / CP
        c = carry if y == 3 else 0
        r = a - v - c
        f = 0x40
        if ((a & 0xF) - (v & 0xF) - c) < 0:
            f |= 0x20
        if r < 0:
            f |= 0x10
        r &= 0xFF
        if y != 7:
            s[R_A] = r
    elif y == 4:  # AND
        r = a & v
        f = 0x20
        s[R_A] = r
    elif y == 5:  # XOR
        r = a ^ v
        s[R_A] = r
    else:  # OR
        r = a | v
        s[R_A] = r
    if r == 0:
        f |= 0x80
    s[R_F] = f


@jit_inline
def _inc_dec(s: NDArray[np.int64], v: int, dec: bool) -> int:
    f = int(s[R_F]) & 0x10
    if dec:
        r = (v - 1) & 0xFF
        f |= 0x40
        if (v & 0xF) == 0:
            f |= 0x20
    else:
        r = (v + 1) & 0xFF
        if (v & 0xF) == 0xF:
            f |= 0x20
    if r == 0:
        f |= 0x80
    s[R_F] = f
    return r


@jit
def _daa(s: NDArray[np.int64]) -> None:
    a = int(s[R_A])
    f = int(s[R_F])
    n = f & 0x40
    carry = f & 0x10
    adj = 0
    if (f & 0x20) or (not n and (a & 0xF) > 9):
        adj |= 0x06
    if carry or (not n and a > 0x99):
        adj |= 0x60
        carry = 0x10
    a = (a - adj) if n else (a + adj)
    a &= 0xFF
    s[R_A] = a
    s[R_F] = n | carry | (0x80 if a == 0 else 0)


@jit_inline
def _rot(s: NDArray[np.int64], y: int, v: int) -> int:
    """CB-prefix rotate/shift group. Sets flags, returns the result."""
    cin = (int(s[R_F]) >> 4) & 1
    if y == 0:  # RLC
        c = v >> 7
        r = ((v << 1) | c) & 0xFF
    elif y == 1:  # RRC
        c = v & 1
        r = (v >> 1) | (c << 7)
    elif y == 2:  # RL
        c = v >> 7
        r = ((v << 1) | cin) & 0xFF
    elif y == 3:  # RR
        c = v & 1
        r = (v >> 1) | (cin << 7)
    elif y == 4:  # SLA
        c = v >> 7
        r = (v << 1) & 0xFF
    elif y == 5:  # SRA
        c = v & 1
        r = (v >> 1) | (v & 0x80)
    elif y == 6:  # SWAP
        c = 0
        r = ((v << 4) | (v >> 4)) & 0xFF
    else:  # SRL
        c = v & 1
        r = v >> 1
    s[R_F] = (0x80 if r == 0 else 0) | (c << 4)
    return r


@jit
def _cb(
    m: NDArray[np.uint8], rom: NDArray[np.uint8], ram: NDArray[np.uint8], s: NDArray[np.int64]
) -> int:
    op = _fetch8(m, rom, ram, s)
    x = op >> 6
    y = (op >> 3) & 7
    z = op & 7
    v = _get_r(m, rom, ram, s, z)
    if x == 0:
        _set_r(m, rom, ram, s, z, _rot(s, y, v))
        return 16 if z == 6 else 8
    if x == 1:  # BIT
        f = (int(s[R_F]) & 0x10) | 0x20
        if ((v >> y) & 1) == 0:
            f |= 0x80
        s[R_F] = f
        return 12 if z == 6 else 8
    if x == 2:  # RES
        _set_r(m, rom, ram, s, z, v & ~(1 << y))
    else:  # SET
        _set_r(m, rom, ram, s, z, v | (1 << y))
    return 16 if z == 6 else 8


@jit
def _add_sp_e(s: NDArray[np.int64], e: int) -> int:
    """Shared by ADD SP,e and LD HL,SP+e. Returns the 16-bit result."""
    sp = int(s[SP])
    e8 = e & 0xFF
    f = 0
    if ((sp & 0xF) + (e8 & 0xF)) > 0xF:
        f |= 0x20
    if ((sp & 0xFF) + e8) > 0xFF:
        f |= 0x10
    s[R_F] = f
    return (sp + (e8 ^ 0x80) - 0x80) & 0xFFFF


@jit
def cpu_exec(
    m: NDArray[np.uint8], rom: NDArray[np.uint8], ram: NDArray[np.uint8], s: NDArray[np.int64]
) -> int:
    """Execute one instruction (or interrupt dispatch) and return its T-cycles.

    Memory accesses advance the peripherals as they happen; whatever remains
    undelivered is handled by :func:`cpu_step`."""
    # EI enables interrupts only after the instruction that follows it.
    if s[IME_PENDING] > 0:
        s[IME_PENDING] -= 1
        if s[IME_PENDING] == 0:
            s[IME] = 1

    pending = i64(m[0xFF0F]) & i64(m[0xFFFF]) & 0x1F
    if pending:
        s[HALTED] = 0
        if s[IME]:
            s[IME] = 0
            tick(s)  # dispatch: two internal cycles, high push, vector check, low push
            tick(s)
            sp = int(s[SP])
            pc = int(s[PC])
            cwrite(m, rom, ram, s, (sp - 1) & 0xFFFF, pc >> 8)
            now_pending = i64(m[0xFF0F]) & i64(m[0xFFFF]) & 0x1F
            if now_pending:
                bit = 0
                while not (now_pending & (1 << bit)):
                    bit += 1
                m[0xFF0F] = i64(m[0xFF0F]) & ~(1 << bit)
                vec = 0x40 + bit * 8
            else:
                vec = 0
            cwrite(m, rom, ram, s, (sp - 2) & 0xFFFF, pc & 0xFF)
            s[SP] = (sp - 2) & 0xFFFF
            s[PC] = vec
            return 20
    if s[HALTED]:
        return 4

    pc = int(s[PC])
    op = cread(m, rom, ram, s, pc)
    if s[HALT_BUG]:  # HALT with IME=0 and an interrupt pending: PC fails to advance
        s[HALT_BUG] = 0
    else:
        s[PC] = (pc + 1) & 0xFFFF

    x = op >> 6
    y = (op >> 3) & 7
    z = op & 7

    if x == 1:
        if op == 0x76:  # HALT
            if (not s[IME]) and (i64(m[0xFF0F]) & i64(m[0xFFFF]) & 0x1F):
                s[HALT_BUG] = 1
            else:
                s[HALTED] = 1
            return 4
        _set_r(m, rom, ram, s, y, _get_r(m, rom, ram, s, z))
        return 8 if (y == 6 or z == 6) else 4

    if x == 2:
        _alu(s, y, _get_r(m, rom, ram, s, z))
        return 8 if z == 6 else 4

    p = y >> 1
    q = y & 1

    if x == 0:
        if z == 0:
            if y == 0:
                return 4
            if y == 1:  # LD (a16),SP
                a = _fetch16(m, rom, ram, s)
                sp = int(s[SP])
                cwrite(m, rom, ram, s, a, sp & 0xFF)
                cwrite(m, rom, ram, s, (a + 1) & 0xFFFF, sp >> 8)
                return 20
            if y == 2:  # STOP (the padding byte is skipped, not fetched)
                s[PC] = (int(s[PC]) + 1) & 0xFFFF
                if s[CGB] and s[SPEED_ARMED]:  # CGB speed switch
                    s[SPEED] = 1 - int(s[SPEED])
                    s[SPEED_ARMED] = 0
                    s[DIV_COUNTER] = 0
                    return 8200  # the switch stalls the CPU for 2050 machine cycles
                return 4
            e = _fetch8(m, rom, ram, s)
            if y == 3 or _cond(s, y - 4):  # JR / JR cc
                s[PC] = (int(s[PC]) + (e ^ 0x80) - 0x80) & 0xFFFF
                return 12
            return 8
        if z == 1:
            if q == 0:  # LD rp,nn
                _set_rp(s, p, _fetch16(m, rom, ram, s))
                return 12
            hl = _get_rp(s, 2)  # ADD HL,rp
            v = _get_rp(s, p)
            r = hl + v
            f = int(s[R_F]) & 0x80
            if ((hl & 0xFFF) + (v & 0xFFF)) > 0xFFF:
                f |= 0x20
            if r > 0xFFFF:
                f |= 0x10
            s[R_F] = f
            _set_rp(s, 2, r)
            return 8
        if z == 2:
            if p == 0:
                addr = _get_rp(s, 0)
            elif p == 1:
                addr = _get_rp(s, 1)
            else:
                addr = _get_rp(s, 2)
                _set_rp(s, 2, addr + (1 if p == 2 else -1))
            if q == 0:
                cwrite(m, rom, ram, s, addr, int(s[R_A]))
            else:
                s[R_A] = cread(m, rom, ram, s, addr)
            return 8
        if z == 3:  # INC/DEC rp
            _set_rp(s, p, _get_rp(s, p) + (-1 if q else 1))
            return 8
        if z == 4 or z == 5:  # INC/DEC r
            v = _get_r(m, rom, ram, s, y)
            _set_r(m, rom, ram, s, y, _inc_dec(s, v, z == 5))
            return 12 if y == 6 else 4
        if z == 6:  # LD r,n
            _set_r(m, rom, ram, s, y, _fetch8(m, rom, ram, s))
            return 12 if y == 6 else 8
        # z == 7: accumulator / flag ops
        a = int(s[R_A])
        f = int(s[R_F])
        if y == 0:  # RLCA
            c = a >> 7
            s[R_A] = ((a << 1) | c) & 0xFF
            s[R_F] = c << 4
        elif y == 1:  # RRCA
            c = a & 1
            s[R_A] = (a >> 1) | (c << 7)
            s[R_F] = c << 4
        elif y == 2:  # RLA
            c = a >> 7
            s[R_A] = ((a << 1) | ((f >> 4) & 1)) & 0xFF
            s[R_F] = c << 4
        elif y == 3:  # RRA
            c = a & 1
            s[R_A] = (a >> 1) | (((f >> 4) & 1) << 7)
            s[R_F] = c << 4
        elif y == 4:
            _daa(s)
        elif y == 5:  # CPL
            s[R_A] = a ^ 0xFF
            s[R_F] = f | 0x60
        elif y == 6:  # SCF
            s[R_F] = (f & 0x80) | 0x10
        else:  # CCF
            s[R_F] = (f & 0x80) | ((f & 0x10) ^ 0x10)
        return 4

    # ---- x == 3 -----------------------------------------------------------
    if z == 0:
        if y < 4:  # RET cc
            if _cond(s, y):
                tick(s)  # the condition check takes a cycle before the pops
                s[PC] = _pop(m, rom, ram, s)
                return 20
            return 8
        if y == 4:  # LDH (a8),A
            cwrite(m, rom, ram, s, 0xFF00 | _fetch8(m, rom, ram, s), int(s[R_A]))
            return 12
        if y == 6:  # LDH A,(a8)
            s[R_A] = cread(m, rom, ram, s, 0xFF00 | _fetch8(m, rom, ram, s))
            return 12
        e = _fetch8(m, rom, ram, s)
        r = _add_sp_e(s, e)
        if y == 5:  # ADD SP,e
            s[SP] = r
            return 16
        _set_rp(s, 2, r)  # LD HL,SP+e
        return 12
    if z == 1:
        if q == 0:  # POP
            v = _pop(m, rom, ram, s)
            if p == 3:
                s[R_A] = v >> 8
                s[R_F] = v & 0xF0
            else:
                _set_rp(s, p, v)
            return 12
        if p == 0:  # RET
            s[PC] = _pop(m, rom, ram, s)
            return 16
        if p == 1:  # RETI
            s[PC] = _pop(m, rom, ram, s)
            s[IME] = 1
            return 16
        if p == 2:  # JP HL
            s[PC] = _get_rp(s, 2)
            return 4
        s[SP] = _get_rp(s, 2)  # LD SP,HL
        return 8
    if z == 2:
        if y < 4:  # JP cc,nn
            a = _fetch16(m, rom, ram, s)
            if _cond(s, y):
                s[PC] = a
                return 16
            return 12
        if y == 4:  # LD (C),A
            cwrite(m, rom, ram, s, 0xFF00 | int(s[1]), int(s[R_A]))
            return 8
        if y == 6:  # LD A,(C)
            s[R_A] = cread(m, rom, ram, s, 0xFF00 | int(s[1]))
            return 8
        a = _fetch16(m, rom, ram, s)
        if y == 5:  # LD (a16),A
            cwrite(m, rom, ram, s, a, int(s[R_A]))
        else:  # LD A,(a16)
            s[R_A] = cread(m, rom, ram, s, a)
        return 16
    if z == 3:
        if y == 0:  # JP nn
            s[PC] = _fetch16(m, rom, ram, s)
            return 16
        if y == 1:
            return _cb(m, rom, ram, s)
        if y == 6:  # DI
            s[IME] = 0
            s[IME_PENDING] = 0
            return 4
        if y == 7:  # EI
            if s[IME_PENDING] == 0:
                s[IME_PENDING] = 2
            return 4
        return 4  # undefined opcode
    if z == 4:
        if y < 4:  # CALL cc,nn
            a = _fetch16(m, rom, ram, s)
            if _cond(s, y):
                tick(s)
                _push(m, rom, ram, s, int(s[PC]))
                s[PC] = a
                return 24
            return 12
        return 4
    if z == 5:
        if q == 0:  # PUSH
            tick(s)
            if p == 3:
                _push(m, rom, ram, s, (int(s[R_A]) << 8) | int(s[R_F]))
            else:
                _push(m, rom, ram, s, _get_rp(s, p))
            return 16
        if p == 0:  # CALL nn
            a = _fetch16(m, rom, ram, s)
            tick(s)
            _push(m, rom, ram, s, int(s[PC]))
            s[PC] = a
            return 24
        return 4
    if z == 6:  # ALU A,n
        _alu(s, y, _fetch8(m, rom, ram, s))
        return 8
    # z == 7: RST
    tick(s)
    _push(m, rom, ram, s, int(s[PC]))
    s[PC] = y * 8
    return 16


@jit_inline
def cpu_step(
    m: NDArray[np.uint8], rom: NDArray[np.uint8], ram: NDArray[np.uint8], s: NDArray[np.int64]
) -> int:
    """Execute one instruction; the timer, PPU and APU advance with it."""
    cycles = cpu_exec(m, rom, ram, s)
    finish(m, rom, ram, s, cycles)
    return cycles
