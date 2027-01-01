from __future__ import annotations

from pathlib import Path

import pytest

from gbjit import GameBoy


def joyp(gb: GameBoy, select: int) -> int:
    gb.write(0xFF00, select)
    return gb.read(0xFF00) & 0x0F


def test_nothing_pressed_reads_all_ones() -> None:
    from gbjit import GameBoy, build_rom

    gb = GameBoy(build_rom(b""))
    assert joyp(gb, 0x20) == 0x0F and joyp(gb, 0x10) == 0x0F


def test_directions_and_buttons_are_multiplexed(spin_rom: bytes) -> None:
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


def test_press_raises_joypad_interrupt(spin_rom: bytes) -> None:
    from gbjit import GameBoy

    gb = GameBoy(spin_rom)
    gb.write(0xFF0F, 0)
    gb.press("b")
    assert gb.read(0xFF0F) & 0x10


def test_unknown_button_rejected(spin_rom: bytes) -> None:
    from gbjit import GameBoy

    with pytest.raises(ValueError, match="unknown button"):
        GameBoy(spin_rom).press("turbo")


def test_keybindings_config_maps_multiple_keys(tmp_path: Path) -> None:
    from gbjit.display import _keymap_from_config

    path = tmp_path / "keys.json"
    path.write_text('{"a": ["j", "x"], "rewind": "r"}', encoding="utf-8")

    assert _keymap_from_config(path) == {"j": "a", "x": "a", "r": "rewind"}


def test_keybindings_config_rejects_unknown_actions(tmp_path: Path) -> None:
    from gbjit.display import _keymap_from_config

    path = tmp_path / "keys.json"
    path.write_text('{"turbo": "t"}', encoding="utf-8")

    with pytest.raises(SystemExit, match="unknown keybinding action"):
        _keymap_from_config(path)


def test_rewind_buffer_restores_previous_state(spin_rom: bytes) -> None:
    from gbjit.display import RewindBuffer

    gb = GameBoy(spin_rom)
    history = RewindBuffer()
    history.capture(0, gb.save_state())
    gb.run_frame()
    history.capture(6, gb.save_state())
    later_frame = gb.frames

    assert history.step_back(gb) == 0
    assert gb.frames < later_frame
    assert history.step_back(gb) is None


def test_controller_controls_include_hat_buttons_and_rewind() -> None:
    from gbjit.display import _controller_controls

    class Controller:
        def get_init(self) -> bool:
            return True

        def get_numhats(self) -> int:
            return 1

        def get_hat(self, index: int) -> tuple[int, int]:
            return 1, -1

        def get_numaxes(self) -> int:
            return 2

        def get_axis(self, index: int) -> float:
            return 0.0

        def get_numbuttons(self) -> int:
            return 8

        def get_button(self, index: int) -> bool:
            return index in {0, 4, 7}

        def init(self) -> None:
            pass

    assert _controller_controls([Controller()]) == {"right", "down", "a", "start", "rewind"}
