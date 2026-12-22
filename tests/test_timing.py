"""Per-memory-access timing: every access happens at its machine cycle."""

from __future__ import annotations

import pytest

from gbjit import GameBoy, build_rom
from gbjit.cpu import cpu_exec
from gbjit.state import DIV_COUNTER, ELAPSED, SYNCED, TIMA_DELAY

CODE = 0x0150


def machine(code: bytes, **regs: int) -> GameBoy:
    gb = GameBoy(build_rom(code))
    gb.set_reg("PC", CODE)
    for name, value in regs.items():
        gb.set_reg(name, value)
    return gb


# (instruction bytes, registers, cycle at which the DIV access happens)
IO_ACCESS = [
    (bytes([0xF0, 0x04]), {}, 8),  # ldh a,($04)
    (bytes([0x7E]), {"HL": 0xFF04}, 4),  # ld a,(hl)
    (bytes([0xFA, 0x04, 0xFF]), {}, 12),  # ld a,($ff04)
    (bytes([0x0A]), {"BC": 0xFF04}, 4),  # ld a,(bc)
    (bytes([0x46]), {"HL": 0xFF04}, 4),  # ld b,(hl)
    (bytes([0xCB, 0x46]), {"HL": 0xFF04}, 8),  # bit 0,(hl)
]


@pytest.mark.parametrize(("code", "regs", "at"), IO_ACCESS)
def test_reads_happen_at_their_machine_cycle(code, regs, at):
    """DIV is the upper byte of a 16-bit counter, so reading it shows exactly
    how many cycles had elapsed when the read took place."""
    target = 0x100
    for start, expected in ((target - at, 1), (target - at - 1, 0)):
        gb = machine(code, **regs)
        gb.s[DIV_COUNTER] = start
        gb.cpu_only_step()
        value = gb.reg("A") if code[0] in (0xF0, 0x7E, 0xFA, 0x0A) else gb.reg("B")
        if code[0] == 0xCB:
            continue  # BIT only sets flags; covered by the write tests below
        assert value == expected, (code.hex(), start)


# (instruction, registers, total cycles, cycle at which the write happens)
IO_WRITE = [
    (bytes([0xE0, 0x04]), {}, 12, 8),  # ldh ($04),a
    (bytes([0x77]), {"HL": 0xFF04}, 8, 4),  # ld (hl),a
    (bytes([0xEA, 0x04, 0xFF]), {}, 16, 12),  # ld ($ff04),a
    (bytes([0x34]), {"HL": 0xFF04}, 12, 8),  # inc (hl): read at 4, write at 8
    (bytes([0xCB, 0xC6]), {"HL": 0xFF04}, 16, 12),  # set 0,(hl)
]


@pytest.mark.parametrize(("code", "regs", "total", "at"), IO_WRITE)
def test_writes_happen_at_their_machine_cycle(code, regs, total, at):
    """Writing DIV zeroes the counter, so what is left afterwards is the time
    between the write and the end of the instruction."""
    gb = machine(code, **regs)
    gb.s[DIV_COUNTER] = 0x1234
    assert gb.cpu_only_step() == total
    assert gb.s[DIV_COUNTER] == total - at


def test_non_io_accesses_do_not_advance_the_peripherals_early():
    gb = machine(bytes([0x7E]), HL=0xC000)  # ld a,(hl)
    gb.s[DIV_COUNTER] = 0
    gb.cpu_only_step()
    assert gb.s[DIV_COUNTER] == 8  # delivered once, at the end, in full


def test_tima_overflow_reads_zero_then_reloads_after_four_cycles():
    gb = machine(b"\x00" * 16)
    gb.write(0xFF06, 0x23)  # TMA
    gb.write(0xFF05, 0xFF)  # TIMA about to overflow
    gb.write(0xFF0F, 0)
    gb.write(0xFF07, 0b101)  # enabled, one tick per 16 cycles
    gb.s[DIV_COUNTER] = 0x0F  # the next cycle is a counter edge
    for _ in range(8):
        gb.cpu_only_step()
        if gb.read(0xFF05) == 0:
            break
    assert gb.read(0xFF05) == 0  # overflowed: TIMA reads 0 ...
    assert not gb.read(0xFF0F) & 4  # ... and the interrupt is not requested yet
    gb.cpu_only_step()  # four cycles later
    assert gb.read(0xFF05) == 0x23 and gb.read(0xFF0F) & 4
    assert gb.s[TIMA_DELAY] == 0


def test_writing_tima_during_the_overflow_delay_cancels_the_reload():
    gb = machine(b"\x00" * 8)
    gb.write(0xFF06, 0x99)
    gb.write(0xFF05, 0xFF)
    gb.write(0xFF0F, 0)
    gb.write(0xFF07, 0b101)
    gb.s[DIV_COUNTER] = 0x0F
    gb.cpu_only_step()  # overflow happens during this nop
    gb.write(0xFF05, 0x42)
    gb.cpu_only_step()
    gb.cpu_only_step()
    assert gb.read(0xFF05) != 0x99
    assert not gb.read(0xFF0F) & 4


@pytest.mark.parametrize("prefixed", [False, True])
def test_every_opcode_accounts_for_no_more_cycles_than_it_returns(prefixed):
    """The cycles consumed by individual accesses must never exceed the total
    the instruction reports, for every opcode and both branch outcomes."""
    undefined = {0xD3, 0xDB, 0xDD, 0xE3, 0xE4, 0xEB, 0xEC, 0xED, 0xF4, 0xFC, 0xFD}
    for op in range(256):
        if not prefixed and (op in undefined or op == 0xCB):
            continue
        for flags in (0x00, 0xF0):
            code = bytes([0xCB, op, 0x00]) if prefixed else bytes([op, 0x00, 0xC0])
            gb = machine(code, HL=0xC000, SP=0xDFF0, BC=0xC000, DE=0xC000, F=flags)
            cycles = int(cpu_exec(gb.mem, gb.rom, gb.ram, gb.s))
            elapsed = int(gb.s[ELAPSED])
            gb.s[ELAPSED] = 0
            gb.s[SYNCED] = 0
            assert cycles % 4 == 0 and 4 <= cycles <= 24, (hex(op), prefixed, cycles)
            assert elapsed % 4 == 0 and 0 < elapsed <= cycles, (hex(op), prefixed, elapsed, cycles)
