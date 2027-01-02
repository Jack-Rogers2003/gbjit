"""Cartridge header parsing and validation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

NINTENDO_LOGO_START = 0x104
HEADER_END = 0x150

# cartridge type byte -> (mbc kind used by the core, has battery)
_CART_TYPES: dict[int, tuple[int, bool]] = {
    0x00: (0, False),
    0x01: (1, False),
    0x02: (1, False),
    0x03: (1, True),
    0x05: (2, False),
    0x06: (2, True),
    0x08: (0, False),
    0x09: (0, True),
    0x0F: (3, True),
    0x10: (3, True),
    0x11: (3, False),
    0x12: (3, False),
    0x13: (3, True),
    0x19: (5, False),
    0x1A: (5, False),
    0x1B: (5, True),
    0x1C: (5, False),
    0x1D: (5, False),
    0x1E: (5, True),
    0x20: (6, True),
    0x22: (7, True),
    0xFE: (9, True),
    0xFF: (8, True),
}

_RTC_TYPES = {0x0F, 0x10}  # MBC3 variants that include the real-time clock

_RAM_SIZES = {0: 0, 1: 0x800, 2: 0x2000, 3: 0x8000, 4: 0x20000, 5: 0x10000}


class CartridgeError(ValueError):
    """Raised when a ROM image cannot be used."""


@dataclass(frozen=True)
class Cartridge:
    title: str
    cart_type: int
    mbc: int
    has_battery: bool
    has_rtc: bool
    rom_size: int
    rom_banks: int
    ram_size: int
    cgb_only: bool
    cgb_supported: bool
    header_checksum_ok: bool
    sha256: str

    @classmethod
    def parse(cls, data: bytes) -> "Cartridge":
        if len(data) < 0x8000:
            raise CartridgeError("ROM is smaller than 32 KiB")
        if len(data) > 8 * 1024 * 1024:
            raise CartridgeError("ROM is larger than 8 MiB")
        cart_type = data[0x147]
        if cart_type not in _CART_TYPES:
            raise CartridgeError(f"unsupported cartridge type 0x{cart_type:02X}")
        mbc, battery = _CART_TYPES[cart_type]
        raw_title = data[0x134:0x143]
        title = raw_title.split(b"\x00")[0].decode("ascii", errors="replace").strip()
        checksum = 0
        for byte in data[0x134:0x14D]:
            checksum = (checksum - byte - 1) & 0xFF
        banks = max(2, 1 << (max(len(data) - 1, 1).bit_length() - 14))
        if mbc == 2:
            ram_size = 512
        elif mbc == 7:
            ram_size = 256  # 93LC56 EEPROM (128 x 16-bit words)
        else:
            ram_size = _RAM_SIZES.get(data[0x149], 0)
        return cls(
            title=title,
            cart_type=cart_type,
            mbc=mbc,
            has_battery=battery,
            has_rtc=cart_type in _RTC_TYPES,
            rom_size=len(data),
            rom_banks=banks,
            ram_size=ram_size,
            cgb_only=data[0x143] == 0xC0,
            cgb_supported=data[0x143] in (0x80, 0xC0),
            header_checksum_ok=checksum == data[0x14D],
            sha256=hashlib.sha256(data).hexdigest(),
        )
