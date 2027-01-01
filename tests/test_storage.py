from __future__ import annotations

from pathlib import Path

import pytest

from gbjit import CartridgeError, build_rom, build_workload_rom
from gbjit.service.storage import NotFoundError, Storage


@pytest.fixture
def storage(tmp_path: Path) -> Storage:
    return Storage(tmp_path / "data")


def test_add_rom_is_idempotent(storage: Storage) -> None:
    rom = build_workload_rom()
    first, created = storage.add_rom(rom)
    second, created_again = storage.add_rom(rom)
    assert created and not created_again
    assert first == second
    assert storage.read_rom(first.id) == rom
    assert [r.id for r in storage.list_roms()] == [first.id]


def test_invalid_rom_is_not_stored(storage: Storage) -> None:
    with pytest.raises(CartridgeError):
        storage.add_rom(b"garbage")
    assert storage.list_roms() == []


def test_state_lifecycle(storage: Storage) -> None:
    rom, _ = storage.add_rom(build_workload_rom())
    state = storage.add_state(rom.id, "start", b"blob", frame=7)
    assert storage.get_state(state.id).frame == 7
    assert storage.read_state(state.id) == b"blob"
    assert [s.id for s in storage.list_states(rom.id)] == [state.id]
    storage.delete_state(state.id)
    with pytest.raises(NotFoundError):
        storage.get_state(state.id)


def test_deleting_a_rom_removes_its_states_and_files(storage: Storage) -> None:
    rom, _ = storage.add_rom(build_workload_rom())
    state = storage.add_state(rom.id, "x", b"1", 0)
    storage.delete_rom(rom.id)
    assert storage.list_roms() == []
    assert not (storage.state_dir / f"{state.id}.state").exists()
    assert not (storage.rom_dir / f"{rom.id}.gb").exists()
    with pytest.raises(NotFoundError):
        storage.get_state(state.id)


def test_state_for_unknown_rom_rejected(storage: Storage) -> None:
    with pytest.raises(NotFoundError):
        storage.add_state("nope", "x", b"", 0)


def test_library_survives_reopening(tmp_path: Path) -> None:
    first = Storage(tmp_path)
    rom, _ = first.add_rom(build_rom(b"\x18\xfe", title="PERSIST"))
    assert Storage(tmp_path).get_rom(rom.id).title == "PERSIST"
