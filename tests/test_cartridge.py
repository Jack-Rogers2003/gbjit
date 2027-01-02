from __future__ import annotations

import pytest

from gbjit import Cartridge, CartridgeError, GameBoy, build_rom


def test_parse_header_fields() -> None:
    cart = Cartridge.parse(build_rom(b"", cart_type=0x03, rom_banks=8, ram_code=2, title="HELLO"))
    assert cart.title == "HELLO"
    assert cart.mbc == 1 and cart.has_battery
    assert cart.rom_banks == 8 and cart.ram_size == 0x2000
    assert cart.header_checksum_ok
    assert len(cart.sha256) == 64


def test_parse_mbc2_has_512_byte_ram_regardless_of_header_code() -> None:
    cart = Cartridge.parse(build_rom(b"", cart_type=0x06, rom_banks=8, ram_code=0))
    assert cart.mbc == 2 and cart.has_battery and cart.ram_size == 512


@pytest.mark.parametrize(
    ("cart_type", "expected_mbc", "expected_ram"),
    [(0x20, 6, 0x8000), (0x22, 7, 256), (0xFF, 8, 0x8000), (0xFE, 9, 0x8000)],
)
def test_parse_extended_mappers(cart_type: int, expected_mbc: int, expected_ram: int) -> None:
    cart = Cartridge.parse(build_rom(b"", cart_type=cart_type, rom_banks=8, ram_code=3))
    assert cart.mbc == expected_mbc and cart.has_battery and cart.ram_size == expected_ram


def test_bad_header_checksum_is_reported_not_fatal() -> None:
    rom = bytearray(build_rom(b""))
    rom[0x14D] ^= 0xFF
    assert not Cartridge.parse(bytes(rom)).header_checksum_ok
    GameBoy(bytes(rom))  # still runs


@pytest.mark.parametrize(
    "data",
    [b"", b"\x00" * 100, build_rom(b"", cart_type=0xFC)],
    ids=["empty", "too-small", "unsupported-mapper"],
)
def test_invalid_roms_raise(data: bytes) -> None:
    with pytest.raises(CartridgeError):
        Cartridge.parse(data)


def test_oversized_rom_rejected() -> None:
    with pytest.raises(CartridgeError):
        Cartridge.parse(b"\x00" * (8 * 1024 * 1024 + 1))


def test_non_power_of_two_rom_is_padded() -> None:
    rom = build_rom(b"", rom_banks=2) + b"\x00" * 0x4000  # 48 KiB
    assert Cartridge.parse(rom).rom_banks == 4
    GameBoy(rom)
