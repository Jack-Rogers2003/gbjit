"""gbjit - a Game Boy emulator whose hot loop is compiled with numba."""

from __future__ import annotations

from .cartridge import Cartridge, CartridgeError
from .emulator import PALETTE, GameBoy, StateError
from .link import LinkCable
from .precompile import CompileAborted, ensure_compiled
from .romtools import build_rom, build_serial_rom, build_workload_rom, warmup

__version__ = "0.1.0"

__all__ = [
    "PALETTE",
    "Cartridge",
    "CartridgeError",
    "CompileAborted",
    "GameBoy",
    "LinkCable",
    "StateError",
    "__version__",
    "build_rom",
    "build_serial_rom",
    "build_workload_rom",
    "ensure_compiled",
    "warmup",
]
