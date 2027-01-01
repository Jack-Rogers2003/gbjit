"""CGB double-speed mode (the part of the Game Boy Color that CGB-only test ROMs need)."""

from __future__ import annotations

import numpy as np

from gbjit import GameBoy, build_rom
from gbjit.audio import record
from gbjit.state import SPEED

SWITCH = bytes([0x3E, 0x01, 0xE0, 0x4D, 0x10, 0x00, 0x18, 0xFE])  # arm KEY1; stop; spin
SPIN = b"\x18\xfe"


def cgb(code: bytes = SPIN) -> GameBoy:
    gb = GameBoy(build_rom(code, cgb_only=True))
    gb.set_reg("PC", 0x0150)  # start at the code, skipping the header jump
    return gb


def test_dmg_cartridges_have_no_speed_register() -> None:
    gb = GameBoy(build_rom(SWITCH))
    gb.set_reg("PC", 0x0150)
    assert gb.read(0xFF4D) == 0xFF
    gb.step(6)
    assert gb.s[SPEED] == 0 and gb.read(0xFF4D) == 0xFF
    assert gb.reg("A") == 0x01  # DMG boot value


def test_cgb_only_cartridges_boot_as_a_cgb() -> None:
    gb = cgb()
    assert gb.reg("A") == 0x11
    assert gb.read(0xFF4D) == 0x7E  # normal speed, nothing armed


def test_stop_without_arming_does_not_switch() -> None:
    gb = cgb(bytes([0x10, 0x00]) + SPIN)
    gb.step(3)
    assert gb.s[SPEED] == 0


def test_stop_switches_speed_when_armed() -> None:
    gb = cgb(SWITCH)
    gb.step(2)  # ld a,1 ; ldh (KEY1),a
    assert gb.read(0xFF4D) == 0x7F  # armed
    gb.write(0xFF04, 0)
    assert gb.cpu_only_step() == 8200  # stop: the switch stalls the CPU
    assert gb.read(0xFF4D) == 0xFE  # fast, no longer armed
    assert gb.s[SPEED] == 1


def test_a_second_switch_returns_to_normal_speed() -> None:
    gb = cgb(SWITCH)
    gb.step(3)
    assert gb.s[SPEED] == 1
    gb.set_reg("PC", 0x0150)
    gb.step(3)
    assert gb.s[SPEED] == 0


def test_frames_take_twice_the_cpu_cycles_in_double_speed() -> None:
    gb = cgb(SWITCH)
    gb.step(3)
    gb.run_frame()  # align to a frame boundary
    start = gb.cycles
    gb.run_frames(10)
    assert abs((gb.cycles - start) / 10 - 140448) < 40


def test_audio_still_runs_at_real_time_in_double_speed() -> None:
    gb = cgb(SWITCH)
    gb.step(3)
    gb.run_frame()
    gb.drain_audio()
    samples = record(gb, 60)
    assert abs(len(samples) - 60 * 738.3) < 40  # one second of *PPU* time, not CPU time


def test_timer_counts_cpu_cycles_at_either_speed() -> None:
    def ticks(fast: bool) -> int:
        gb = cgb(SWITCH if fast else SPIN)
        if fast:
            gb.step(3)
        gb.write(0xFF05, 0)
        gb.write(0xFF04, 0)
        gb.write(0xFF07, 0b101)  # one tick per 16 CPU cycles
        gb.step(40)  # 40 jr's, 12 cycles each = 480 cycles
        return int(gb.read(0xFF05))

    assert ticks(False) == ticks(True) == 30


def test_speed_survives_save_state() -> None:
    gb = cgb(SWITCH)
    gb.step(3)
    blob = gb.save_state()
    other = cgb(SWITCH)
    other.load_state(blob)
    assert other.s[SPEED] == 1 and other.read(0xFF4D) == 0xFE
    assert np.array_equal(other.s, gb.s)
