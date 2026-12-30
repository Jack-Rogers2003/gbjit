from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from gbjit import GameBoy, build_rom

ROM_DIR = Path(__file__).parent / "roms"
CODE_START = 0x0150


@pytest.fixture
def asm() -> Callable[..., GameBoy]:
    """Build a machine whose PC points at ``code`` and run ``steps`` instructions."""

    def run(code: bytes, steps: int | None = None, **regs: int) -> GameBoy:
        gb = GameBoy(build_rom(code))
        gb.set_reg("PC", CODE_START)
        for name, value in regs.items():
            gb.set_reg(name, value)
        gb.step(steps if steps is not None else max(1, len(code)))
        return gb

    return run


@pytest.fixture
def spin_rom() -> bytes:
    return build_rom(b"\x18\xfe")  # jr -2


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if ROM_DIR.exists() and any(ROM_DIR.rglob("*.gb")):
        return
    skip = pytest.mark.skip(reason="run scripts/fetch_test_roms.sh to download test ROMs")
    for item in items:
        if "blargg" in item.keywords:
            item.add_marker(skip)
