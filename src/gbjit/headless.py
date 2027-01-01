"""Run a ROM without a window and report what happened.

Test ROMs in the Blargg style print their verdict over the serial port
("Passed" / "Failed"). The runner advances the emulator in batches of frames
(one compiled call per batch) and stops as soon as a verdict shows up.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from .emulator import GameBoy

Status = Literal["passed", "failed", "timeout"]

PASS_MARKERS = (b"Passed", b"passed")
FAIL_MARKERS = (b"Failed", b"failed")


@dataclass(frozen=True)
class HeadlessResult:
    status: Status
    frames: int
    serial: str
    seconds: float
    fps: float
    realtime_factor: float
    screen_sha256: str

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            "status": self.status,
            "frames": self.frames,
            "serial": self.serial,
            "seconds": self.seconds,
            "fps": self.fps,
            "realtime_factor": self.realtime_factor,
            "screen_sha256": self.screen_sha256,
        }


def run_headless(
    rom: bytes,
    *,
    max_frames: int = 3600,
    batch: int = 20,
    stop_on_verdict: bool = True,
    gb: GameBoy | None = None,
) -> HeadlessResult:
    """Emulate up to ``max_frames`` frames.

    ``batch`` is how many frames run per compiled call between serial checks.
    Pass an existing ``gb`` to continue a session instead of booting a new one.
    """
    if max_frames < 0 or batch < 1:
        raise ValueError("max_frames must be >= 0 and batch >= 1")
    gb = gb or GameBoy(rom)
    start_frames = gb.frames
    status: Status = "timeout"
    t0 = time.perf_counter()
    while gb.frames - start_frames < max_frames:
        gb.run_frames(min(batch, max_frames - (gb.frames - start_frames)))
        if stop_on_verdict:
            out = gb.serial_output()
            if any(marker in out for marker in FAIL_MARKERS):
                status = "failed"
                break
            if any(marker in out for marker in PASS_MARKERS):
                status = "passed"
                break
    elapsed = max(time.perf_counter() - t0, 1e-9)
    emulated = gb.frames - start_frames
    return HeadlessResult(
        status=status,
        frames=emulated,
        serial=gb.serial_output().decode("ascii", errors="replace"),
        seconds=elapsed,
        fps=emulated / elapsed,
        realtime_factor=emulated / elapsed / 59.7275,
        screen_sha256=gb.screen_hash(),
    )
