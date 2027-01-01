"""Run community test ROMs through the headless runner.

Fetch them first with ``scripts/fetch_test_roms.sh``; the tests are skipped
when the ROMs are not present.
"""

from __future__ import annotations

import hashlib

import pytest

from conftest import ROM_DIR
from gbjit.headless import run_headless

CPU_INSTRS = sorted(p.name for p in ROM_DIR.glob("[0-9][0-9]-*.gb")) if ROM_DIR.exists() else []


@pytest.mark.blargg
@pytest.mark.parametrize("name", CPU_INSTRS or ["(fetch ROMs first)"])
def test_cpu_instrs_individual(name: str) -> None:
    result = run_headless((ROM_DIR / name).read_bytes(), max_frames=3000)
    assert result.status == "passed", result.serial


@pytest.mark.blargg
def test_cpu_instrs_combined() -> None:
    result = run_headless((ROM_DIR / "cpu_instrs.gb").read_bytes(), max_frames=6000)
    assert result.status == "passed", result.serial
    assert "Passed all tests" in result.serial


@pytest.mark.blargg
def test_instr_timing() -> None:
    result = run_headless((ROM_DIR / "instr_timing.gb").read_bytes(), max_frames=600)
    assert result.status == "passed", result.serial


# SHA-256 of the 160x144 shade buffer when dmg-acid2 renders correctly. It was
# produced by an emulator whose output is pixel-identical to the reference
# image published with the test ROM.
ACID2_SCREEN_SHA256 = "f844ea760a6f1fe137f7f992c7ab1c72d34c7fcd3a807b4174a78eb04a32a458"
CGB_ACID2_RGB_SHA256 = "df86492849e620d0cd2d421013795997d083ddc2a1ef216b44bf6b9b2f603803"


@pytest.mark.blargg
def test_dmg_acid2_matches_reference_screen() -> None:
    from gbjit import GameBoy

    gb = GameBoy((ROM_DIR / "dmg-acid2.gb").read_bytes())
    gb.run_frames(60)
    assert gb.screen_hash() == ACID2_SCREEN_SHA256


@pytest.mark.blargg
def test_cgb_acid2_matches_reference_screen() -> None:
    from gbjit import GameBoy

    path = ROM_DIR / "cgb-acid2.gbc"
    if not path.exists():
        pytest.skip("run scripts/fetch_test_roms.sh to download cgb-acid2")
    gb = GameBoy(path.read_bytes())
    gb.run_frames(60)
    assert hashlib.sha256(gb.fb_rgb.tobytes()).hexdigest() == CGB_ACID2_RGB_SHA256


# The dmg_sound ROMs show their verdict on screen only (nothing on the serial
# port), so each is checked by the hash of the final 160x144 screen. Every hash
# below is the "Passed" screen, all twelve ROMs.

SOUND_PASSED_SCREENS = {
    "01-registers": "889a65d03aafcb1eaf083cc5c427d52131df4ea5f94b18696e4e0ba22c761980",
    "02-len_ctr": "fe526b2e378dba4ce9b8b840badcc38cc97dc624400ab78274d51e25754e1b03",
    "03-trigger": "d91b281e25a0dbfd4e99d65a3f85a02af6890f895a524fe8fa3ee1082a6fcac9",
    "04-sweep": "71a290cd6ddb153346161d61a4df49d81ea5891d730e9984d3a19f0cafbe1325",
    "05-sweep_details": "c6bab1edd188870cd45c9b66938a9544a1b48f94cc81ea4759feb674c2a37c6a",
    "06-overflow_on_trigger": "ab0917bbc7bb37e7391ee4d8ca6f081973efb96ddbd9b8348d5386a2f965dd5c",
    "07-len_sweep_period_sync": "369d16a00aa27bcbfc14005afeb534cfe8a26217686aa1762f93977344168947",
    "08-len_ctr_during_power": "5c9d5695656d3fc1f1d8a8667afcd925e115d56754191da9aa902014164412a4",
    "09-wave_read_while_on": "26bb0a120351c825a3d1a4cf7fa6714daccb2a4d6a8e9b9232cb4af4ae818358",
    "10-wave_trigger_while_on": "6c3e65749f09606c83c31e1923ca2938daad7fba5e49ed695caef24dff71dc0b",
    "11-regs_after_power": "be757e3af99787512f4a5c1701c75750781689f8c013cd9d3743b2f9ce76e585",
    "12-wave_write_while_on": "d9d8e15275108ace66ecec6205bf13e4fb4bee1ecb3582745e36916ff9ebe14c",
}


CGB_SOUND_PASSED_SCREENS = {
    "01-registers": "889a65d03aafcb1eaf083cc5c427d52131df4ea5f94b18696e4e0ba22c761980",
    "02-len_ctr": "fe526b2e378dba4ce9b8b840badcc38cc97dc624400ab78274d51e25754e1b03",
    "03-trigger": "d91b281e25a0dbfd4e99d65a3f85a02af6890f895a524fe8fa3ee1082a6fcac9",
    "04-sweep": "71a290cd6ddb153346161d61a4df49d81ea5891d730e9984d3a19f0cafbe1325",
    "05-sweep_details": "c6bab1edd188870cd45c9b66938a9544a1b48f94cc81ea4759feb674c2a37c6a",
    "06-overflow_on_trigger": "ab0917bbc7bb37e7391ee4d8ca6f081973efb96ddbd9b8348d5386a2f965dd5c",
    "07-len_sweep_period_sync": "369d16a00aa27bcbfc14005afeb534cfe8a26217686aa1762f93977344168947",
    "08-len_ctr_during_power": "17c56954d6ac6c9ac2d7af2da86f558dc6c32dd1ed6a32e415c278b73ba25956",
    "09-wave_read_while_on": "c9f99894d01beee8ffbc46469391fc4add81bbb8786945ac6779a74296b1afdc",
    "10-wave_trigger_while_on": "6b34336ec27338140b0ac33d3d4bb936bf966ced21aade77076853f9e4552ab7",
    "11-regs_after_power": "be757e3af99787512f4a5c1701c75750781689f8c013cd9d3743b2f9ce76e585",
    "12-wave": "560fd13e9ce1ebe567a96a357e8dc721711b1a7ae17d01105ba9089dee2a6bb1",
}


@pytest.mark.blargg
@pytest.mark.parametrize("name", sorted(SOUND_PASSED_SCREENS))
def test_dmg_sound(name: str) -> None:
    from gbjit import GameBoy

    path = ROM_DIR / "dmg_sound" / f"{name}.gb"
    if not path.exists():
        pytest.skip("run scripts/fetch_test_roms.sh to download the sound ROMs")
    gb = GameBoy(path.read_bytes())
    gb.run_frames(1500)
    assert gb.screen_hash() == SOUND_PASSED_SCREENS[name]


@pytest.mark.blargg
@pytest.mark.parametrize("name", sorted(CGB_SOUND_PASSED_SCREENS))
def test_cgb_sound(name: str) -> None:
    from gbjit import GameBoy

    path = ROM_DIR / "cgb_sound" / f"{name}.gb"
    if not path.exists():
        pytest.skip("run scripts/fetch_test_roms.sh to download the sound ROMs")
    gb = GameBoy(path.read_bytes())
    gb.run_frames(1500)
    assert gb.screen_hash() == CGB_SOUND_PASSED_SCREENS[name]


# --- memory access timing -----------------------------------------------------
MEM_TIMING_SERIAL = [
    "mem_timing_individual_01-read_timing",
    "mem_timing_individual_02-write_timing",
    "mem_timing_individual_03-modify_timing",
    "mem_timing_mem_timing",
]

# The mem_timing-2 ROMs report on screen only; hashes of their "Passed" screens.
MEM_TIMING2_SCREENS = {
    "01-read_timing": "3760ee8b57c6c2ab056d4b7d031f2faff9776798952ec86792d42612709d5182",
    "02-write_timing": "9188cba9c59c99056ae1d3c826647f0cd20fc06e42d419d2b7e58813c2ce787d",
    "03-modify_timing": "55c3c37f0cb5f9c806294aef2d8ca6c884c9067f61c1213df4bfcad8c22ac157",
}


def _timing_rom(name: str) -> bytes:
    path = ROM_DIR / "timing" / f"{name}.gb"
    if not path.exists():
        pytest.skip("run scripts/fetch_test_roms.sh to download the timing ROMs")
    return path.read_bytes()


@pytest.mark.blargg
@pytest.mark.parametrize("name", MEM_TIMING_SERIAL)
def test_mem_timing(name: str) -> None:
    result = run_headless(_timing_rom(name), max_frames=3000)
    assert result.status == "passed", result.serial


@pytest.mark.blargg
@pytest.mark.parametrize("name", sorted(MEM_TIMING2_SCREENS))
def test_mem_timing_2(name: str) -> None:
    from gbjit import GameBoy

    gb = GameBoy(_timing_rom(f"mem_timing-2_rom_singles_{name}"))
    gb.run_frames(1800)
    assert gb.screen_hash() == MEM_TIMING2_SCREENS[name]


@pytest.mark.blargg
def test_interrupt_time() -> None:
    """CGB-only ROM: interrupt dispatch takes 13 cycles at normal and double speed.
    Reports on screen only; this is the hash of its "Passed" screen."""
    from gbjit import GameBoy

    gb = GameBoy(_timing_rom("interrupt_time"))
    gb.run_frames(1500)
    assert gb.screen_hash() == "6f81b7f4a06e9985cfccd6a4ea58a6ed2096c4e8f057c942f87f822fb9114a04"
