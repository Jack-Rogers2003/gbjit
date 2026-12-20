from __future__ import annotations

import pytest


def joyp(gb, select: int) -> int:
    gb.write(0xFF00, select)
    return gb.read(0xFF00) & 0x0F


def test_nothing_pressed_reads_all_ones():
    from gbjit import GameBoy, build_rom

    gb = GameBoy(build_rom(b""))
    assert joyp(gb, 0x20) == 0x0F and joyp(gb, 0x10) == 0x0F


def test_directions_and_buttons_are_multiplexed(spin_rom):
    from gbjit import GameBoy

    gb = GameBoy(spin_rom)
    gb.press("right", "a")
    assert joyp(gb, 0x20) == 0b1110  # directions selected: right = bit 0
    assert joyp(gb, 0x10) == 0b1110  # buttons selected: A = bit 0
    gb.release("right")
    assert joyp(gb, 0x20) == 0x0F
    gb.press("start", "down")
    assert joyp(gb, 0x10) == 0b0110  # A + Start
    assert joyp(gb, 0x20) == 0b0111  # Down


def test_press_raises_joypad_interrupt(spin_rom):
    from gbjit import GameBoy

    gb = GameBoy(spin_rom)
    gb.write(0xFF0F, 0)
    gb.press("b")
    assert gb.read(0xFF0F) & 0x10


def test_unknown_button_rejected(spin_rom):
    from gbjit import GameBoy

    with pytest.raises(ValueError, match="unknown button"):
        GameBoy(spin_rom).press("turbo")
