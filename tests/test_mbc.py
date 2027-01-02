from __future__ import annotations

import pytest

from gbjit import GameBoy, build_rom


def banked_rom(cart_type: int, banks: int, ram_code: int = 0) -> bytes:
    """Every bank starts (at offset $200) with its own bank number."""
    extra = {b * 0x4000 + 0x200: bytes([b & 0xFF, b >> 8]) for b in range(banks)}
    return build_rom(b"", cart_type=cart_type, rom_banks=banks, ram_code=ram_code, extra=extra)


def bank_at_4000(gb: GameBoy) -> int:
    return gb.read(0x4200) | (gb.read(0x4201) << 8)


def test_rom_only_has_fixed_banks() -> None:
    gb = GameBoy(banked_rom(0x00, 2))
    assert gb.read(0x0200) == 0 and gb.read(0x4200) == 1
    gb.write(0x2000, 0)  # ignored
    assert gb.read(0x4200) == 1


def test_mbc1_rom_banking_and_zero_maps_to_one() -> None:
    gb = GameBoy(banked_rom(0x01, 16))
    assert bank_at_4000(gb) == 1
    gb.write(0x2000, 5)
    assert bank_at_4000(gb) == 5
    gb.write(0x2000, 0)
    assert bank_at_4000(gb) == 1
    gb.write(0x2000, 0x13)  # wraps modulo the bank count
    assert bank_at_4000(gb) == 3


def test_mbc1_upper_bits_and_mode_1_remaps_bank_0() -> None:
    gb = GameBoy(banked_rom(0x01, 64))
    gb.write(0x4000, 1)  # upper bank bits
    gb.write(0x2000, 2)
    assert bank_at_4000(gb) == 0x22
    assert gb.read(0x0200) == 0  # mode 0: $0000 stays on bank 0
    gb.write(0x6000, 1)
    assert gb.read(0x0200) == 0x20  # mode 1: $0000 follows the upper bits


def test_mbc1_ram_enable_and_banking() -> None:
    gb = GameBoy(banked_rom(0x03, 4, ram_code=3))
    gb.write(0xA000, 0x42)
    assert gb.read(0xA000) == 0xFF  # RAM disabled
    gb.write(0x0000, 0x0A)
    gb.write(0xA000, 0x42)
    assert gb.read(0xA000) == 0x42
    gb.write(0x6000, 1)
    gb.write(0x4000, 2)
    assert gb.read(0xA000) == 0  # different RAM bank
    gb.write(0xA000, 0x77)
    gb.write(0x4000, 0)
    assert gb.read(0xA000) == 0x42
    gb.write(0x0000, 0x00)
    assert gb.read(0xA000) == 0xFF
    assert gb.save_ram()[0] == 0x42


def test_mbc3_seven_bit_rom_bank_and_ram() -> None:
    gb = GameBoy(banked_rom(0x13, 128, ram_code=3))
    gb.write(0x2000, 0x7F)
    assert bank_at_4000(gb) == 0x7F
    gb.write(0x2000, 0)
    assert bank_at_4000(gb) == 1
    gb.write(0x0000, 0x0A)
    gb.write(0x4000, 1)
    gb.write(0xA010, 9)
    gb.write(0x4000, 0)
    assert gb.read(0xA010) == 0
    gb.write(0x4000, 1)
    assert gb.read(0xA010) == 9


def test_mbc5_nine_bit_bank_and_bank_zero() -> None:
    gb = GameBoy(banked_rom(0x19, 512))
    gb.write(0x2000, 0xFF)
    gb.write(0x3000, 1)
    assert bank_at_4000(gb) == 0x1FF
    gb.write(0x3000, 0)
    gb.write(0x2000, 0)
    assert bank_at_4000(gb) == 0  # MBC5 can map bank 0 at $4000


def test_mbc2_rom_banking_and_4bit_internal_ram() -> None:
    gb = GameBoy(banked_rom(0x06, 16, ram_code=0))
    assert bank_at_4000(gb) == 1
    # Bit 8 of address = 1 selects ROM bank (lower 4 bits, 0 -> 1)
    gb.write(0x2100, 0x0D)
    assert bank_at_4000(gb) == 0x0D
    gb.write(0x2100, 0x10)  # lower 4 bits are 0 -> maps to bank 1
    assert bank_at_4000(gb) == 1
    # Bit 8 of address = 0 controls RAM enable (0x0A enables)
    gb.write(0xA000, 0x5A)
    assert gb.read(0xA000) == 0xFF  # RAM disabled
    gb.write(0x0000, 0x0A)
    assert gb.read(0xA000) == 0xF0  # upper nibble always reads as 1
    gb.write(0xA000, 0x5A)
    assert gb.read(0xA000) == 0xFA  # lower 4 bits stored, upper 4 bits read as 1
    assert gb.read(0xA200) == 0xFA  # 512-byte RAM wraps across $A000-$BFFF
    gb.write(0x0100, 0x00)  # bit 8 = 1 selects ROM bank, does not disable RAM
    assert gb.read(0xA000) == 0xFA
    gb.write(0x0000, 0x00)  # bit 8 = 0 disables RAM
    assert gb.read(0xA000) == 0xFF


def test_mbc6_dual_8k_rom_and_4k_ram_windows() -> None:
    extra = {b * 0x2000 + 0x200: bytes([b]) for b in range(16)}
    rom = build_rom(b"", cart_type=0x20, rom_banks=8, ram_code=3, extra=extra)
    gb = GameBoy(rom)
    gb.write(0x2000, 3)  # ROM bank A -> $4000-$5FFF
    gb.write(0x3000, 5)  # ROM bank B -> $6000-$7FFF
    assert gb.read(0x4200) == 3
    assert gb.read(0x6200) == 5

    gb.write(0x0000, 0x0A)  # enable RAM
    gb.write(0x0400, 1)  # RAM bank A -> $A000-$AFFF
    gb.write(0x0800, 2)  # RAM bank B -> $B000-$BFFF
    gb.write(0xA010, 0x11)
    gb.write(0xB010, 0x22)
    assert gb.read(0xA010) == 0x11 and gb.read(0xB010) == 0x22
    gb.write(0x0400, 2)  # point A at bank 2
    assert gb.read(0xA010) == 0x22


def _mbc7_ee_pulse(gb: GameBoy, cs: int, di: int) -> int:
    base = (cs << 7) | (di << 1)
    gb.write(0xA080, base)
    gb.write(0xA080, base | 0x40)  # rising CLK
    return gb.read(0xA080) & 1


def _mbc7_ee_send(gb: GameBoy, op_addr: int, data: int | None = None) -> int:
    _mbc7_ee_pulse(gb, 0, 0)  # CS low resets
    _mbc7_ee_pulse(gb, 1, 1)  # start bit
    for shift in range(9, -1, -1):
        _mbc7_ee_pulse(gb, 1, (op_addr >> shift) & 1)
    if data is not None:
        for shift in range(15, -1, -1):
            _mbc7_ee_pulse(gb, 1, (data >> shift) & 1)
        _mbc7_ee_pulse(gb, 0, 0)
        return 0
    val = 0
    for _ in range(16):
        val = (val << 1) | _mbc7_ee_pulse(gb, 1, 0)
    _mbc7_ee_pulse(gb, 0, 0)
    return val


def test_mbc7_accelerometer_and_eeprom_round_trip() -> None:
    gb = GameBoy(banked_rom(0x22, 16))
    gb.write(0x2000, 4)
    assert bank_at_4000(gb) == 4
    assert gb.read(0xA020) == 0xFF  # locked until both enables are set
    gb.write(0x0000, 0x0A)
    gb.write(0x4000, 0x40)
    assert (gb.read(0xA020) | (gb.read(0xA030) << 8)) == 0x81D0
    assert (gb.read(0xA040) | (gb.read(0xA050) << 8)) == 0x81D0

    _mbc7_ee_send(gb, 0b00_11000000)  # EWEN (write enable)
    _mbc7_ee_send(gb, (0b01 << 8) | 0x05, 0xCAFE)  # WRITE addr 5
    assert _mbc7_ee_send(gb, (0b10 << 8) | 0x05) == 0xCAFE  # READ addr 5
    assert gb.save_ram()[0x05 * 2 : 0x05 * 2 + 2] == b"\xca\xfe"


def test_huc1_and_huc3_banking_and_modes() -> None:
    huc1 = GameBoy(banked_rom(0xFF, 64, ram_code=3))
    huc1.write(0x2000, 0x25)
    assert bank_at_4000(huc1) == 0x25
    huc1.write(0x4000, 2)
    huc1.write(0xA005, 0x33)
    huc1.write(0x4000, 0)
    assert huc1.read(0xA005) == 0
    huc1.write(0x4000, 2)
    assert huc1.read(0xA005) == 0x33
    huc1.write(0x0000, 0x0E)  # IR mode
    assert huc1.read(0xA000) == 0xC0

    huc3 = GameBoy(banked_rom(0xFE, 64, ram_code=3))
    huc3.write(0x2000, 0x2A)
    assert bank_at_4000(huc3) == 0x2A
    huc3.write(0x0000, 0x0A)
    huc3.write(0x4000, 1)
    huc3.write(0xA001, 0x77)
    assert huc3.read(0xA001) == 0x77
    huc3.write(0x0000, 0x0D)  # HuC3 command/status mode
    assert huc3.read(0xA000) == 0x01


def test_echo_ram_mirrors_work_ram() -> None:
    gb = GameBoy(banked_rom(0x00, 2))
    gb.write(0xC123, 0x5A)
    assert gb.read(0xE123) == 0x5A
    gb.write(0xE200, 0x33)
    assert gb.read(0xC200) == 0x33


def test_unusable_region_reads_ff_and_ignores_writes() -> None:
    gb = GameBoy(banked_rom(0x00, 2))
    gb.write(0xFEA5, 0x12)
    assert gb.read(0xFEA5) == 0xFF


@pytest.mark.parametrize("size_code", [0, 1, 2, 3])
def test_ram_wraps_instead_of_overflowing(size_code: int) -> None:
    gb = GameBoy(banked_rom(0x03, 2, ram_code=size_code))
    gb.write(0x0000, 0x0A)
    gb.write(0xBFFF, 1)  # last byte of the window must never fault
    gb.read(0xBFFF)
