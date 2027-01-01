from __future__ import annotations

import pytest

from gbjit import GameBoy, build_rom


@pytest.fixture
def gb(spin_rom: bytes) -> GameBoy:
    return GameBoy(spin_rom)


def test_div_increments_every_256_cycles(gb: GameBoy) -> None:
    gb.write(0xFF04, 0)  # reset
    assert gb.read(0xFF04) == 0
    cycles = 0
    while cycles < 256:
        cycles += gb.step(1)
    assert gb.read(0xFF04) == 1


def test_div_write_resets(gb: GameBoy) -> None:
    gb.step(500)
    assert gb.read(0xFF04) != 0 or gb.cycles < 256
    gb.write(0xFF04, 0x55)
    assert gb.read(0xFF04) == 0


@pytest.mark.parametrize(("tac", "period"), [(0b100, 1024), (0b101, 16), (0b110, 64), (0b111, 256)])
def test_tima_frequency(gb: GameBoy, tac: int, period: int) -> None:
    gb.write(0xFF04, 0)
    gb.write(0xFF05, 0)
    gb.write(0xFF07, tac)
    elapsed = 0
    while elapsed < period * 10:
        elapsed += gb.step(1)
    # Instructions are 12 cycles long, so allow one tick of slack either way.
    assert abs(gb.read(0xFF05) - elapsed // period) <= 1


def test_tima_overflow_reloads_tma_and_requests_interrupt(gb: GameBoy) -> None:
    gb.write(0xFF0F, 0)
    gb.write(0xFF06, 0xAB)
    gb.write(0xFF05, 0xFF)
    gb.write(0xFF04, 0)
    gb.write(0xFF07, 0b101)  # every 16 cycles
    gb.step(3)
    assert gb.read(0xFF0F) & 0x04
    assert gb.read(0xFF05) >= 0xAB


def test_timer_disabled_does_not_count(gb: GameBoy) -> None:
    gb.write(0xFF05, 0)
    gb.write(0xFF07, 0b001)  # enable bit clear
    gb.step(500)
    assert gb.read(0xFF05) == 0


def test_timer_irq_drives_interrupt_handler() -> None:
    # Handler at $0050 increments B; main loop enables the timer interrupt.
    code = bytes(
        [
            0x3E, 0x04, 0xE0, 0xFF,  # ld a,4 ; ldh (IE),a
            0x3E, 0x05, 0xE0, 0x07,  # ld a,5 ; ldh (TAC),a   (enable, 262144 Hz)
            0xFB,                    # ei
            0x18, 0xFE,              # jr -2
        ]
    )  # fmt: skip
    rom = build_rom(code, extra={0x50: bytes([0x04, 0xD9])})  # inc b ; reti
    gb = GameBoy(rom)
    gb.run_frames(2)
    # TIMA overflows every 256 ticks * 16 cycles = 4096 cycles: ~34 times in 2 frames
    assert 32 <= gb.reg("B") <= 36
