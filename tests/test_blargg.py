"""Run community test ROMs through the headless runner.

Fetch them first with ``scripts/fetch_test_roms.sh``; the tests are skipped
when the ROMs are not present.
"""

from __future__ import annotations

import pytest

from conftest import ROM_DIR
from gbjit.headless import run_headless

CPU_INSTRS = sorted(p.name for p in ROM_DIR.glob("[0-9][0-9]-*.gb")) if ROM_DIR.exists() else []


@pytest.mark.blargg
@pytest.mark.parametrize("name", CPU_INSTRS or ["(fetch ROMs first)"])
def test_cpu_instrs_individual(name):
    result = run_headless((ROM_DIR / name).read_bytes(), max_frames=3000)
    assert result.status == "passed", result.serial


@pytest.mark.blargg
def test_cpu_instrs_combined():
    result = run_headless((ROM_DIR / "cpu_instrs.gb").read_bytes(), max_frames=6000)
    assert result.status == "passed", result.serial
    assert "Passed all tests" in result.serial


@pytest.mark.blargg
def test_instr_timing():
    result = run_headless((ROM_DIR / "instr_timing.gb").read_bytes(), max_frames=600)
    assert result.status == "passed", result.serial


# SHA-256 of the 160x144 shade buffer when dmg-acid2 renders correctly. It was
# produced by an emulator whose output is pixel-identical to the reference
# image published with the test ROM.
ACID2_SCREEN_SHA256 = "f844ea760a6f1fe137f7f992c7ab1c72d34c7fcd3a807b4174a78eb04a32a458"


@pytest.mark.blargg
def test_dmg_acid2_matches_reference_screen():
    from gbjit import GameBoy

    gb = GameBoy((ROM_DIR / "dmg-acid2.gb").read_bytes())
    gb.run_frames(60)
    assert gb.screen_hash() == ACID2_SCREEN_SHA256
