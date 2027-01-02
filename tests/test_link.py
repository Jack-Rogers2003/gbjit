from __future__ import annotations

from gbjit import GameBoy, LinkCable, build_rom


def _serial_master_rom(byte: int) -> bytes:
    # Load A -> SB ($FF01), start internal-clock transfer ($81 -> $FF02), then spin.
    return build_rom(bytes([0x3E, byte, 0xE0, 0x01, 0x3E, 0x81, 0xE0, 0x02, 0x18, 0xFE]))


def _serial_slave_rom(byte: int) -> bytes:
    # Load A -> SB ($FF01), arm external-clock transfer ($80 -> $FF02), then spin.
    return build_rom(bytes([0x3E, byte, 0xE0, 0x01, 0x3E, 0x80, 0xE0, 0x02, 0x18, 0xFE]))


def test_disconnected_serial_reads_ff() -> None:
    gb = GameBoy(_serial_master_rom(0x42))
    gb.step(1000)
    assert gb.read(0xFF01) == 0xFF
    assert not (gb.read(0xFF02) & 0x80)
    assert gb.read(0xFF0F) & 0x08


def test_link_cable_exchanges_bytes_between_master_and_slave() -> None:
    master = GameBoy(_serial_master_rom(0x5A))
    slave = GameBoy(_serial_slave_rom(0xA5))
    # Arm the slave's external-clock transfer before master starts.
    slave.step(4)

    cable = LinkCable(master, slave)
    cable.run_frames(1)

    assert master.read(0xFF01) == 0xA5
    assert slave.read(0xFF01) == 0x5A
    assert not (master.read(0xFF02) & 0x80)
    assert not (slave.read(0xFF02) & 0x80)
    assert master.read(0xFF0F) & 0x08
    assert slave.read(0xFF0F) & 0x08
