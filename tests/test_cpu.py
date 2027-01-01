from __future__ import annotations

import random
from collections.abc import Callable

import pytest

from conftest import CODE_START
from gbjit import GameBoy, build_rom

Z, N, H, C = 0x80, 0x40, 0x20, 0x10


def test_ld_immediate_and_register_moves(asm: Callable[..., GameBoy]) -> None:
    gb = asm(bytes([0x06, 0x12, 0x0E, 0x34, 0x78, 0x51]), 4)  # ld b,12; ld c,34; ld a,b; ld d,c
    assert (gb.reg("A"), gb.reg("B"), gb.reg("C"), gb.reg("D")) == (0x12, 0x12, 0x34, 0x34)


def test_ld_16bit_and_hl_indirect(asm: Callable[..., GameBoy]) -> None:
    # ld hl,$c000 ; ld (hl),$5a ; ld a,(hl) ; inc hl
    gb = asm(bytes([0x21, 0x00, 0xC0, 0x36, 0x5A, 0x7E, 0x23]), 4)
    assert gb.read(0xC000) == 0x5A
    assert gb.reg("A") == 0x5A
    assert gb.reg("HL") == 0xC001


def test_hl_post_increment_and_decrement(asm: Callable[..., GameBoy]) -> None:
    # ld hl,$c010 ; ld a,7 ; ld (hl+),a ; ld (hl-),a
    gb = asm(bytes([0x21, 0x10, 0xC0, 0x3E, 0x07, 0x22, 0x32]), 4)
    assert gb.read(0xC010) == 7 and gb.read(0xC011) == 7
    assert gb.reg("HL") == 0xC010


def test_ldh_and_ld_c(asm: Callable[..., GameBoy]) -> None:
    # ld a,$99 ; ldh ($80),a ; ld c,$81 ; ld (c),a
    gb = asm(bytes([0x3E, 0x99, 0xE0, 0x80, 0x0E, 0x81, 0xE2]), 4)
    assert gb.read(0xFF80) == 0x99 and gb.read(0xFF81) == 0x99


def reference_alu(op: int, a: int, v: int, carry: int) -> tuple[int, int]:
    """Straightforward model of the 8 accumulator ALU operations."""
    if op in (0, 1):
        c = carry if op == 1 else 0
        r = a + v + c
        f = (H if (a & 15) + (v & 15) + c > 15 else 0) | (C if r > 255 else 0)
        return r & 255, f | (Z if r & 255 == 0 else 0)
    if op in (2, 3, 7):
        c = carry if op == 3 else 0
        r = a - v - c
        f = N | (H if (a & 15) - (v & 15) - c < 0 else 0) | (C if r < 0 else 0)
        res = r & 255
        return (a if op == 7 else res), f | (Z if res == 0 else 0)
    if op == 4:
        r = a & v
        return r, H | (Z if r == 0 else 0)
    r = a ^ v if op == 5 else a | v
    return r, Z if r == 0 else 0


@pytest.mark.parametrize("op", range(8))
def test_alu_matches_reference_model(op: int) -> None:
    rng = random.Random(1234 + op)
    gb = GameBoy(build_rom(bytes([0x80 | (op << 3) | 0])))  # <alu> A,B
    for _ in range(300):
        a, v, carry = rng.randrange(256), rng.randrange(256), rng.randrange(2)
        gb.set_reg("PC", CODE_START)
        gb.set_reg("A", a)
        gb.set_reg("B", v)
        gb.set_reg("F", C if carry else 0)
        gb.step(1)
        want_a, want_f = reference_alu(op, a, v, carry)
        assert (gb.reg("A"), gb.reg("F")) == (want_a, want_f), (op, a, v, carry)


def test_inc_dec_preserve_carry(asm: Callable[..., GameBoy]) -> None:
    gb = asm(bytes([0x04]), 1, B=0xFF, F=C)  # inc b
    assert gb.reg("B") == 0 and gb.reg("F") == Z | H | C
    gb = asm(bytes([0x05]), 1, B=0x10, F=C)  # dec b
    assert gb.reg("B") == 0x0F and gb.reg("F") == N | H | C


def test_daa_after_bcd_addition(asm: Callable[..., GameBoy]) -> None:
    # 15 + 27 = 42 in BCD
    gb = asm(bytes([0x3E, 0x15, 0xC6, 0x27, 0x27]), 3)
    assert gb.reg("A") == 0x42
    # 99 + 01 = 100 -> A=00 with carry
    gb = asm(bytes([0x3E, 0x99, 0xC6, 0x01, 0x27]), 3)
    assert gb.reg("A") == 0x00 and gb.reg("F") & C


def test_rotates_and_cb_ops(asm: Callable[..., GameBoy]) -> None:
    gb = asm(bytes([0xCB, 0x37]), 1, A=0xF1)  # swap a
    assert gb.reg("A") == 0x1F
    gb = asm(bytes([0xCB, 0x7C]), 1, H=0x80)  # bit 7,h
    assert not gb.reg("F") & Z
    gb = asm(bytes([0xCB, 0xC0, 0xCB, 0x80]), 2, B=0x00)  # set 0,b ; res 0,b
    assert gb.reg("B") == 0
    gb = asm(bytes([0x07]), 1, A=0x85)  # rlca
    assert gb.reg("A") == 0x0B and gb.reg("F") == C


def test_cb_on_hl_memory(asm: Callable[..., GameBoy]) -> None:
    gb = asm(bytes([0x21, 0x00, 0xC0, 0x36, 0x01, 0xCB, 0x26]), 3)  # sla (hl)
    assert gb.read(0xC000) == 0x02


def test_sixteen_bit_arithmetic_flags(asm: Callable[..., GameBoy]) -> None:
    gb = asm(bytes([0x09]), 1, HL=0x0FFF, BC=0x0001, F=0)  # add hl,bc
    assert gb.reg("HL") == 0x1000 and gb.reg("F") == H
    gb = asm(bytes([0x09]), 1, HL=0xFFFF, BC=0x0001, F=0)
    assert gb.reg("HL") == 0 and gb.reg("F") == H | C
    gb = asm(bytes([0xE8, 0xFF]), 1, SP=0x0001)  # add sp,-1
    assert gb.reg("SP") == 0x0000 and gb.reg("F") == H | C
    gb = asm(bytes([0xF8, 0x02]), 1, SP=0x00FF)  # ld hl,sp+2
    assert gb.reg("HL") == 0x0101 and gb.reg("F") == H | C


def test_push_pop_af_masks_low_flag_bits(asm: Callable[..., GameBoy]) -> None:
    gb = asm(bytes([0xC5, 0xF1]), 2, BC=0x12FF)  # push bc ; pop af
    assert gb.reg("A") == 0x12 and gb.reg("F") == 0xF0


def test_call_ret_and_stack_pointer(asm: Callable[..., GameBoy]) -> None:
    # call $0160 ; (at $0160) ret
    gb = GameBoy(build_rom(bytes([0xCD, 0x60, 0x01]), extra={0x160: b"\xc9"}))
    gb.set_reg("PC", CODE_START)
    gb.step(1)
    assert gb.pc == 0x0160 and gb.reg("SP") == 0xFFFC
    gb.step(1)
    assert gb.pc == CODE_START + 3 and gb.reg("SP") == 0xFFFE


def test_rst_jumps_to_vector(asm: Callable[..., GameBoy]) -> None:
    gb = asm(bytes([0xFF]), 1)  # rst $38
    assert gb.pc == 0x0038


@pytest.mark.parametrize(
    ("code", "flags", "taken_pc", "cycles_taken", "cycles_not"),
    [
        (bytes([0x20, 0x05]), 0, CODE_START + 7, 12, 8),  # jr nz
        (bytes([0xC2, 0x00, 0x02]), 0, 0x0200, 16, 12),  # jp nz
        (bytes([0xC4, 0x00, 0x02]), 0, 0x0200, 24, 12),  # call nz
    ],
)
def test_conditional_cycle_counts(
    code: bytes, flags: int, taken_pc: int, cycles_taken: int, cycles_not: int
) -> None:
    gb = GameBoy(build_rom(code))
    gb.set_reg("PC", CODE_START)
    gb.set_reg("F", flags)  # NZ true
    assert gb.cpu_only_step() == cycles_taken
    assert gb.pc == taken_pc
    gb.set_reg("PC", CODE_START)
    gb.set_reg("F", Z)  # NZ false
    assert gb.cpu_only_step() == cycles_not


@pytest.mark.parametrize(
    ("code", "cycles"),
    [
        (bytes([0x00]), 4),
        (bytes([0x3E, 0x01]), 8),
        (bytes([0x36, 0x01]), 12),
        (bytes([0x34]), 12),
        (bytes([0xEA, 0x00, 0xC0]), 16),
        (bytes([0x08, 0x00, 0xC0]), 20),
        (bytes([0xC5]), 16),
        (bytes([0xCB, 0x00]), 8),
        (bytes([0xCB, 0x06]), 16),
        (bytes([0xCB, 0x46]), 12),
    ],
)
def test_instruction_cycle_counts(code: bytes, cycles: int) -> None:
    gb = GameBoy(build_rom(code))
    gb.set_reg("PC", CODE_START)
    gb.set_reg("HL", 0xC000)
    assert gb.cpu_only_step() == cycles


def test_ei_takes_effect_after_next_instruction() -> None:
    # ei ; nop ; nop   with a pending VBlank interrupt
    gb = GameBoy(build_rom(bytes([0xFB, 0x00, 0x00])))
    gb.set_reg("PC", CODE_START)
    gb.write(0xFFFF, 0x01)
    gb.write(0xFF0F, 0x01)
    gb.cpu_only_step()  # ei
    assert not gb.ime
    gb.cpu_only_step()  # nop (interrupt must NOT fire before this completes)
    assert gb.pc == CODE_START + 2
    cycles = gb.cpu_only_step()  # dispatch
    assert cycles == 20 and gb.pc == 0x0040
    assert not gb.ime and gb.read(0xFF0F) & 1 == 0


def test_interrupt_priority_lowest_bit_first() -> None:
    gb = GameBoy(build_rom(b"\x00"))
    gb.set_reg("PC", CODE_START)
    gb.s[10] = 1  # IME
    gb.write(0xFFFF, 0x1F)
    gb.write(0xFF0F, 0x14)  # timer (bit 2) and joypad (bit 4)
    gb.cpu_only_step()
    assert gb.pc == 0x0050


def test_halt_wakes_on_interrupt_and_resumes() -> None:
    gb = GameBoy(build_rom(bytes([0x76, 0x3C])))  # halt ; inc a
    gb.set_reg("PC", CODE_START)
    gb.set_reg("A", 0)
    gb.write(0xFFFF, 0x04)
    gb.write(0xFF0F, 0x00)
    gb.cpu_only_step()
    for _ in range(5):
        assert gb.cpu_only_step() == 4  # idling
    assert gb.reg("A") == 0
    gb.write(0xFF0F, 0x04)  # IME is off: wakes without dispatching
    gb.cpu_only_step()
    assert gb.reg("A") == 1


def test_halt_bug_repeats_next_byte() -> None:
    # IME=0 with an interrupt already pending: HALT does not halt and the
    # following byte is executed twice.
    gb = GameBoy(build_rom(bytes([0x76, 0x3C])))  # halt ; inc a
    gb.set_reg("PC", CODE_START)
    gb.set_reg("A", 0)
    gb.write(0xFFFF, 0x01)
    gb.write(0xFF0F, 0x01)
    gb.step(3)
    assert gb.reg("A") == 2
