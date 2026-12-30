"""Helpers for building tiny ROM images in memory (tests, warm-up, demos)."""

from __future__ import annotations

from ._cache import mark_warm
from .emulator import GameBoy


def build_rom(
    code: bytes = b"",
    *,
    entry: int = 0x0100,
    cart_type: int = 0x00,
    rom_banks: int = 2,
    ram_code: int = 0x00,
    title: str = "TEST",
    cgb_only: bool = False,
    cgb_supported: bool = False,
    extra: dict[int, bytes] | None = None,
) -> bytes:
    """Create a ROM with a valid header and ``code`` placed at ``entry``.

    ``extra`` maps absolute ROM offsets to byte strings (interrupt vectors,
    data in other banks, ...). The entry point gets a ``JP`` to ``0x0150``
    when ``entry`` is the standard ``0x0100`` and ``code`` is placed there.
    """
    rom = bytearray(rom_banks * 0x4000)
    if entry == 0x0100:
        rom[0x100:0x104] = b"\x00\xc3\x50\x01"  # NOP; JP $0150
        rom[0x150 : 0x150 + len(code)] = code
    else:
        rom[entry : entry + len(code)] = code
    t = title.encode("ascii")[:15]
    rom[0x134 : 0x134 + len(t)] = t
    if cgb_only:
        rom[0x143] = 0xC0
    elif cgb_supported:
        rom[0x143] = 0x80
    rom[0x147] = cart_type
    size_code = max(0, (rom_banks * 0x4000 // 0x8000).bit_length() - 1)
    rom[0x148] = size_code
    rom[0x149] = ram_code
    checksum = 0
    for byte in rom[0x134:0x14D]:
        checksum = (checksum - byte - 1) & 0xFF
    rom[0x14D] = checksum
    for offset, blob in (extra or {}).items():
        rom[offset : offset + len(blob)] = blob
    return bytes(rom)


def warmup() -> float:
    """Compile (or load from cache) every jitted function; returns seconds.

    Used at container build time so the first request does not pay the cost.
    """
    import time

    start = time.perf_counter()
    gb = GameBoy(build_rom(b"\x18\xfe"))  # JR -2: spin forever
    gb.step(4)
    gb.run_frames(2)
    gb.press("a")
    gb.release("a")
    mark_warm()
    return time.perf_counter() - start


def build_workload_rom(*, cgb_only: bool = False) -> bytes:
    """A synthetic ROM that loops over ALU ops and RAM writes with the LCD on.

    Used by the benchmark when no real ROM is supplied. The loop keeps HL
    inside work RAM so it never touches I/O registers.
    """
    code = bytes(
        [
            0x21, 0x00, 0xC0,  # ld hl,$c000
            0x7E,              # loop: ld a,(hl)
            0xC6, 0x03,        #       add a,3
            0x22,              #       ld (hl+),a
            0xAD,              #       xor l
            0x07,              #       rlca
            0x47,              #       ld b,a
            0x04,              #       inc b
            0x0D,              #       dec c
            0x7C,              #       ld a,h
            0xF6, 0xC0,        #       or $c0
            0xE6, 0xDF,        #       and $df
            0x67,              #       ld h,a
            0x18, 0xEF,        #       jr loop
        ]
    )  # fmt: skip
    return build_rom(code, title="WORKLOAD_CGB" if cgb_only else "WORKLOAD", cgb_only=cgb_only)


def build_serial_rom(message: bytes) -> bytes:
    """A ROM that prints ``message`` over the serial port and then spins.

    Mimics how community test ROMs report their verdict, so it exercises the
    headless runner and the service without needing any third-party ROM.
    """
    code = bytearray()
    for byte in message:
        code += bytes([0x3E, byte, 0xE0, 0x01, 0x3E, 0x81, 0xE0, 0x02])  # ld a,c; ldh (1),a; ...
    code += b"\x18\xfe"  # jr -2
    return build_rom(bytes(code), title="SERIAL")
