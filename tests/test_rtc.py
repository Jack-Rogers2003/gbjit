from __future__ import annotations

import pytest

from gbjit import Cartridge, GameBoy, StateError, build_rom
from gbjit.state import CYCLES, CYCLES_PER_SECOND

SEC, MIN, HOUR, DAY_LO, DAY_HI = 0x08, 0x09, 0x0A, 0x0B, 0x0C
HALT, CARRY = 0x40, 0x80


def rtc_rom(cart_type: int = 0x10) -> bytes:
    return build_rom(b"", cart_type=cart_type, rom_banks=4, ram_code=2)


@pytest.fixture
def gb() -> GameBoy:
    machine = GameBoy(rtc_rom())
    machine.write(0x0000, 0x0A)  # enable RAM / RTC
    return machine


def advance(gb: GameBoy, seconds: float) -> None:
    gb.s[CYCLES] += int(seconds * CYCLES_PER_SECOND)


def latch(gb: GameBoy) -> None:
    gb.write(0x6000, 0)
    gb.write(0x6000, 1)


def read_reg(gb: GameBoy, reg: int) -> int:
    gb.write(0x4000, reg)
    return gb.read(0xA000)


def write_reg(gb: GameBoy, reg: int, value: int) -> None:
    gb.write(0x4000, reg)
    gb.write(0xA000, value)


def test_cartridge_header_reports_rtc() -> None:
    assert Cartridge.parse(rtc_rom(0x10)).has_rtc
    assert Cartridge.parse(rtc_rom(0x0F)).has_rtc
    assert not Cartridge.parse(rtc_rom(0x13)).has_rtc


def test_clock_follows_emulated_time(gb: GameBoy) -> None:
    latch(gb)
    assert read_reg(gb, SEC) == 0
    advance(gb, 3)
    latch(gb)
    assert read_reg(gb, SEC) == 3


def test_reads_return_the_latched_snapshot(gb: GameBoy) -> None:
    advance(gb, 5)
    latch(gb)
    advance(gb, 10)
    assert read_reg(gb, SEC) == 5  # not relatched yet
    latch(gb)
    assert read_reg(gb, SEC) == 15


def test_latch_needs_a_zero_then_one_sequence(gb: GameBoy) -> None:
    advance(gb, 7)
    gb.write(0x6000, 1)
    gb.write(0x6000, 1)
    assert read_reg(gb, SEC) == 0
    gb.write(0x6000, 0)
    gb.write(0x6000, 1)
    assert read_reg(gb, SEC) == 7


def test_fields_roll_over(gb: GameBoy) -> None:
    advance(gb, 2 * 86400 + 3 * 3600 + 4 * 60 + 5)
    latch(gb)
    assert read_reg(gb, SEC) == 5
    assert read_reg(gb, MIN) == 4
    assert read_reg(gb, HOUR) == 3
    assert read_reg(gb, DAY_LO) == 2
    assert read_reg(gb, DAY_HI) == 0


def test_day_counter_carry_is_sticky(gb: GameBoy) -> None:
    write_reg(gb, DAY_LO, 0xFF)
    write_reg(gb, DAY_HI, 0x01)  # day 511
    advance(gb, 86400)  # one more day: wraps to 0 and sets carry
    latch(gb)
    assert read_reg(gb, DAY_LO) == 0
    assert read_reg(gb, DAY_HI) == CARRY
    advance(gb, 86400)
    latch(gb)
    assert read_reg(gb, DAY_LO) == 1
    assert read_reg(gb, DAY_HI) & CARRY  # stays set until the game clears it


def test_halt_freezes_the_clock(gb: GameBoy) -> None:
    advance(gb, 10)
    write_reg(gb, DAY_HI, HALT)
    advance(gb, 100)
    latch(gb)
    assert read_reg(gb, SEC) == 10
    assert read_reg(gb, DAY_HI) & HALT
    write_reg(gb, DAY_HI, 0)  # resume
    advance(gb, 5)
    latch(gb)
    assert read_reg(gb, SEC) == 15  # the halted 100 s were not counted


def test_writing_registers_sets_the_clock(gb: GameBoy) -> None:
    write_reg(gb, SEC, 30)
    write_reg(gb, MIN, 59)
    write_reg(gb, HOUR, 23)
    advance(gb, 31)
    latch(gb)
    assert read_reg(gb, SEC) == 1
    assert read_reg(gb, MIN) == 0
    assert read_reg(gb, HOUR) == 0
    assert read_reg(gb, DAY_LO) == 1


def test_rtc_not_visible_while_ram_disabled(gb: GameBoy) -> None:
    gb.write(0x0000, 0x00)
    assert read_reg(gb, SEC) == 0xFF


def test_switching_back_to_ram_banks_still_works(gb: GameBoy) -> None:
    gb.write(0x4000, 0)
    gb.write(0xA000, 0x5A)
    assert read_reg(gb, SEC) == 0
    gb.write(0x4000, 0)
    assert gb.read(0xA000) == 0x5A


def test_mbc3_without_rtc_ignores_rtc_selection() -> None:
    plain = GameBoy(rtc_rom(0x13))
    plain.write(0x0000, 0x0A)
    assert read_reg(plain, SEC) == 0xFF


def test_clock_survives_save_state(gb: GameBoy) -> None:
    advance(gb, 42)
    latch(gb)
    blob = gb.save_state()
    other = GameBoy(rtc_rom())
    other.load_state(blob)
    advance(other, 20)
    latch(other)
    assert read_reg(other, SEC) == 2  # 42 + 20 = 62 s -> 1 min 2 s
    assert read_reg(other, MIN) == 1


def test_save_ram_footer_roundtrip_and_offline_catch_up(gb: GameBoy) -> None:
    gb.write(0xA000, 0)  # (RAM bank 0 is not selected here; harmless)
    advance(gb, 90)
    saved = gb.save_ram(now=1_000_000)
    assert len(saved) == len(gb.ram) + 48

    restored = GameBoy(rtc_rom())
    restored.load_ram(saved, now=1_000_000 + 120)  # two minutes passed while off
    restored.write(0x0000, 0x0A)
    latch(restored)
    assert read_reg(restored, SEC) == 30  # 90 s + 120 s = 3 min 30 s
    assert read_reg(restored, MIN) == 3


def test_halted_clock_does_not_catch_up_offline(gb: GameBoy) -> None:
    advance(gb, 10)
    write_reg(gb, DAY_HI, HALT)
    saved = gb.save_ram(now=500)
    restored = GameBoy(rtc_rom())
    restored.load_ram(saved, now=500 + 3600)
    restored.write(0x0000, 0x0A)
    latch(restored)
    assert read_reg(restored, SEC) == 10 and read_reg(restored, HOUR) == 0


def test_ram_only_save_still_loads_on_rtc_cartridge(gb: GameBoy) -> None:
    restored = GameBoy(rtc_rom())
    restored.load_ram(bytes(len(restored.ram)))
    with pytest.raises(StateError):
        restored.load_ram(bytes(len(restored.ram) + 5))
