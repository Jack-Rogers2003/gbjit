"""Mooneye-style test ROMs (verdict in the CPU registers)."""

from __future__ import annotations

import pytest

from conftest import ROM_DIR
from gbjit import build_rom
from gbjit.mooneye import run_mooneye

MOONEYE_PPU = ROM_DIR / "mooneye" / "ppu"
PPU_ROMS = sorted(p.name for p in MOONEYE_PPU.glob("*.gb")) if MOONEYE_PPU.exists() else []
MOONEYE_ACCEPTANCE = ROM_DIR / "mooneye" / "acceptance"
ACCEPTANCE_ROMS = (
    sorted(p.relative_to(MOONEYE_ACCEPTANCE).as_posix() for p in MOONEYE_ACCEPTANCE.rglob("*.gb"))
    if MOONEYE_ACCEPTANCE.exists()
    else []
)


def regs_program(b: int, c: int, d: int, e: int, h: int, lo: int) -> bytes:
    code = bytes([0x06, b, 0x0E, c, 0x16, d, 0x1E, e, 0x26, h, 0x2E, lo])
    return build_rom(code + b"\x18\xfe")


def test_runner_recognises_a_pass() -> None:
    assert run_mooneye(regs_program(3, 5, 8, 13, 21, 34), max_frames=5).verdict == "passed"


def test_runner_recognises_a_failure() -> None:
    assert run_mooneye(regs_program(*(0x42,) * 6), max_frames=5).verdict == "failed"


def test_runner_times_out_when_there_is_no_verdict() -> None:
    assert run_mooneye(build_rom(b"\x18\xfe"), max_frames=5).verdict == "timeout"


@pytest.mark.blargg
@pytest.mark.parametrize("name", PPU_ROMS or ["(fetch ROMs first)"])
def test_mooneye_ppu(name: str) -> None:
    path = MOONEYE_PPU / name
    if not path.exists():
        pytest.skip("run scripts/fetch_test_roms.sh to download the Mooneye ROMs")
    result = run_mooneye(path.read_bytes(), max_frames=900)
    assert result.verdict == "passed", name


@pytest.mark.blargg
@pytest.mark.parametrize("name", ACCEPTANCE_ROMS or ["(fetch ROMs first)"])
def test_mooneye_acceptance(name: str) -> None:
    path = MOONEYE_ACCEPTANCE / name
    if not path.exists():
        pytest.skip("run scripts/fetch_test_roms.sh to download the Mooneye ROMs")
    result = run_mooneye(path.read_bytes(), max_frames=900)
    assert result.verdict == "passed", name
