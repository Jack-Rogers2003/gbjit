from __future__ import annotations

import pytest

from gbjit import GameBoy, StateError, build_rom, build_workload_rom


def test_state_roundtrip_is_deterministic() -> None:
    gb = GameBoy(build_workload_rom())
    gb.run_frames(5)
    blob = gb.save_state()
    gb.run_frames(10)
    expected = (gb.screen_hash(), gb.cycles, gb.reg("HL"))

    other = GameBoy(build_workload_rom())
    other.load_state(blob)
    other.run_frames(10)
    assert (other.screen_hash(), other.cycles, other.reg("HL")) == expected


def test_load_rewinds_the_same_machine() -> None:
    gb = GameBoy(build_workload_rom())
    gb.run_frames(3)
    blob = gb.save_state()
    frames = gb.frames
    gb.run_frames(20)
    gb.load_state(blob)
    assert gb.frames == frames


def test_state_for_another_rom_is_rejected() -> None:
    blob = GameBoy(build_workload_rom()).save_state()
    with pytest.raises(StateError, match="different ROM"):
        GameBoy(build_rom(b"\x18\xfe")).load_state(blob)


@pytest.mark.parametrize("blob", [b"", b"not a state", b"PK\x03\x04" + b"\x00" * 30])
def test_corrupt_state_is_rejected(blob: bytes) -> None:
    with pytest.raises(StateError):
        GameBoy(build_workload_rom()).load_state(blob)


def test_state_is_compact() -> None:
    assert len(GameBoy(build_workload_rom()).save_state()) < 64 * 1024


def test_battery_ram_roundtrip_and_size_check() -> None:
    gb = GameBoy(build_rom(b"", cart_type=0x03, ram_code=2))
    gb.write(0x0000, 0x0A)
    gb.write(0xA000, 0x99)
    data = gb.save_ram()
    other = GameBoy(build_rom(b"", cart_type=0x03, ram_code=2))
    other.load_ram(data)
    other.write(0x0000, 0x0A)
    assert other.read(0xA000) == 0x99
    with pytest.raises(StateError):
        other.load_ram(b"\x00" * 10)
