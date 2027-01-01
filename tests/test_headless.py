from __future__ import annotations

from typing import TypedDict

import pytest

from gbjit import build_rom, build_serial_rom
from gbjit.headless import run_headless


class HeadlessOptions(TypedDict, total=False):
    max_frames: int
    batch: int


def test_passed_verdict_stops_early() -> None:
    result = run_headless(build_serial_rom(b"Passed\n"), max_frames=600)
    assert result.status == "passed"
    assert result.frames < 600
    assert result.serial == "Passed\n"


def test_failed_verdict_wins_over_timeout() -> None:
    result = run_headless(build_serial_rom(b"Failed #3\n"), max_frames=600)
    assert result.status == "failed" and "#3" in result.serial


def test_timeout_runs_exactly_max_frames(spin_rom: bytes) -> None:
    result = run_headless(spin_rom, max_frames=45, batch=10)
    assert result.status == "timeout" and result.frames == 45
    assert result.fps > 0 and len(result.screen_sha256) == 64


def test_verdict_can_be_ignored() -> None:
    result = run_headless(build_serial_rom(b"Passed"), max_frames=30, stop_on_verdict=False)
    assert result.status == "timeout" and result.frames == 30


def test_identical_runs_produce_identical_screens() -> None:
    rom = build_rom(b"\x18\xfe")
    assert (
        run_headless(rom, max_frames=10).screen_sha256
        == run_headless(rom, max_frames=10).screen_sha256
    )


@pytest.mark.parametrize("kwargs", [{"max_frames": -1}, {"batch": 0}])
def test_invalid_arguments(spin_rom: bytes, kwargs: HeadlessOptions) -> None:
    with pytest.raises(ValueError, match="max_frames"):
        run_headless(spin_rom, **kwargs)
