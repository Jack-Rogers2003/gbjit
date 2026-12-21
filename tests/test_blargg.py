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


# The dmg_sound ROMs show their verdict on screen only (nothing on the serial
# port), so each is checked by the hash of the final 160x144 screen. Every hash
# below is the "Passed" screen. Not listed: 09-wave read while on, 10-wave
# trigger while on and 12-wave write while on. They probe wave-RAM access timing
# to the cycle, which needs per-memory-access timing (see the README roadmap).
SOUND_PASSED_SCREENS = {
    "01-registers": "889a65d03aafcb1eaf083cc5c427d52131df4ea5f94b18696e4e0ba22c761980",
    "02-len_ctr": "fe526b2e378dba4ce9b8b840badcc38cc97dc624400ab78274d51e25754e1b03",
    "03-trigger": "d91b281e25a0dbfd4e99d65a3f85a02af6890f895a524fe8fa3ee1082a6fcac9",
    "04-sweep": "71a290cd6ddb153346161d61a4df49d81ea5891d730e9984d3a19f0cafbe1325",
    "05-sweep_details": "c6bab1edd188870cd45c9b66938a9544a1b48f94cc81ea4759feb674c2a37c6a",
    "06-overflow_on_trigger": "ab0917bbc7bb37e7391ee4d8ca6f081973efb96ddbd9b8348d5386a2f965dd5c",
    "07-len_sweep_period_sync": "369d16a00aa27bcbfc14005afeb534cfe8a26217686aa1762f93977344168947",
    "08-len_ctr_during_power": "5c9d5695656d3fc1f1d8a8667afcd925e115d56754191da9aa902014164412a4",
    "11-regs_after_power": "be757e3af99787512f4a5c1701c75750781689f8c013cd9d3743b2f9ce76e585",
}


@pytest.mark.blargg
@pytest.mark.parametrize("name", sorted(SOUND_PASSED_SCREENS))
def test_dmg_sound(name):
    from gbjit import GameBoy

    path = ROM_DIR / "dmg_sound" / f"{name}.gb"
    if not path.exists():
        pytest.skip("run scripts/fetch_test_roms.sh to download the sound ROMs")
    gb = GameBoy(path.read_bytes())
    gb.run_frames(1500)
    assert gb.screen_hash() == SOUND_PASSED_SCREENS[name]
