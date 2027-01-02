from __future__ import annotations

import pytest

from gbjit import GameBoy

SOLID_1 = bytes([0xFF, 0x00] * 8)  # every pixel colour 1
SOLID_2 = bytes([0x00, 0xFF] * 8)  # every pixel colour 2


def load_tile(gb: GameBoy, index: int, data: bytes) -> None:
    for i, b in enumerate(data):
        gb.write(0x8000 + index * 16 + i, b)


@pytest.fixture
def gb(spin_rom: bytes) -> GameBoy:
    gb = GameBoy(spin_rom)
    gb.write(0xFF47, 0xE4)  # identity palette: colour n -> shade n
    gb.write(0xFF48, 0xE4)
    gb.write(0xFF49, 0xE4)
    return gb


def test_vblank_interrupt_and_frame_pacing(gb: GameBoy) -> None:
    gb.write(0xFF0F, 0)
    gb.run_frame()
    assert gb.read(0xFF0F) & 0x01
    assert gb.read(0xFF44) == 144
    before = gb.cycles
    gb.run_frame()
    assert gb.cycles - before == pytest.approx(70224, abs=24)


def test_ly_counts_through_all_lines() -> None:
    from gbjit import build_rom

    # LY=153 only lasts 8 dots on hardware, so sample with 4-cycle NOPs across a full frame.
    gb = GameBoy(build_rom(b"\x00" * 0x7E00))
    seen = set()
    for _ in range(18000):
        gb.step(1)
        seen.add(gb.read(0xFF44))
    assert seen == set(range(154))


def test_stat_modes_cycle_during_a_visible_line(gb: GameBoy) -> None:
    modes = []
    for _ in range(7000):
        gb.step(1)
        if gb.read(0xFF44) < 144:
            modes.append(gb.read(0xFF41) & 3)
    assert {0, 2, 3} <= set(modes)


def test_stat_vblank_and_lyc_interrupts(gb: GameBoy) -> None:
    gb.write(0xFF45, 10)
    gb.write(0xFF41, 0x40)  # LYC=LY interrupt
    gb.write(0xFF0F, 0)
    for _ in range(3000):
        gb.step(1)
        if gb.read(0xFF0F) & 0x02:
            break
    assert gb.read(0xFF0F) & 0x02
    assert gb.read(0xFF44) == 10
    assert gb.read(0xFF41) & 0x04


def test_background_tile_renders(gb: GameBoy) -> None:
    load_tile(gb, 1, SOLID_1)
    gb.write(0x9800, 1)  # top-left map entry
    gb.run_frames(2)
    shades = gb.shades()
    assert (shades[0:8, 0:8] == 1).all()
    assert (shades[0:8, 8:16] == 0).all()
    assert (shades[8:16, 0:8] == 0).all()


def test_scroll_moves_the_background(gb: GameBoy) -> None:
    load_tile(gb, 1, SOLID_1)
    gb.write(0x9801, 1)  # second tile column
    gb.write(0xFF43, 8)  # SCX = 8
    gb.run_frames(2)
    assert (gb.shades()[0:8, 0:8] == 1).all()


def test_signed_tile_addressing(gb: GameBoy) -> None:
    # LCDC bit 4 clear: tile 0 lives at $9000 and index 128 maps to $8800.
    gb.write(0xFF40, 0x81)
    for i, b in enumerate(SOLID_2):
        gb.write(0x8800 + i, b)
    gb.write(0x9800, 0x80)
    gb.run_frames(2)
    assert (gb.shades()[0:8, 0:8] == 2).all()


def test_window_overlays_background(gb: GameBoy) -> None:
    load_tile(gb, 1, SOLID_2)
    gb.write(0x9800, 1)
    gb.write(0xFF40, 0x91 | 0x20 | 0x08)  # window on, BG map $9C00 (blank)
    gb.write(0xFF4A, 0)
    gb.write(0xFF4B, 7)
    gb.run_frames(2)
    assert (gb.shades()[0:8, 0:8] == 2).all()
    assert (gb.shades()[0:8, 8:16] == 0).all()


def place_sprite(gb: GameBoy, slot: int, y: int, x: int, tile: int, attr: int = 0) -> None:
    base = 0xFE00 + slot * 4
    for i, b in enumerate((y, x, tile, attr)):
        gb.write(base + i, b)


def test_sprite_renders_with_transparency(gb: GameBoy) -> None:
    load_tile(gb, 2, bytes([0x80, 0x00] + [0x00, 0x00] * 7))  # one opaque pixel
    place_sprite(gb, 0, 16, 8, 2)
    gb.write(0xFF40, 0x93)
    gb.run_frames(2)
    shades = gb.shades()
    assert shades[0, 0] == 1
    assert shades[0, 1] == 0 and shades[1, 0] == 0


def test_sprite_flips(gb: GameBoy) -> None:
    load_tile(gb, 2, bytes([0x80, 0x00] + [0x00, 0x00] * 7))
    place_sprite(gb, 0, 16, 8, 2, attr=0x20)  # x flip
    gb.write(0xFF40, 0x93)
    gb.run_frames(2)
    assert gb.shades()[0, 7] == 1 and gb.shades()[0, 0] == 0


def test_sprite_behind_background_priority(gb: GameBoy) -> None:
    load_tile(gb, 1, SOLID_2)
    load_tile(gb, 2, SOLID_1)
    gb.write(0x9800, 1)
    place_sprite(gb, 0, 16, 8, 2, attr=0x80)  # behind BG colours 1-3
    place_sprite(gb, 1, 16, 16, 2, attr=0x80)  # over blank BG
    gb.write(0xFF40, 0x93)
    gb.run_frames(2)
    assert gb.shades()[0, 0] == 2  # BG wins
    assert gb.shades()[0, 8] == 1  # sprite visible over colour 0


def test_lower_x_sprite_has_priority(gb: GameBoy) -> None:
    load_tile(gb, 2, SOLID_1)
    load_tile(gb, 3, SOLID_2)
    place_sprite(gb, 0, 16, 12, 3)  # OAM index 0 but larger X
    place_sprite(gb, 1, 16, 8, 2)  # smaller X wins the overlap
    gb.write(0xFF40, 0x93)
    gb.run_frames(2)
    assert gb.shades()[0, 4] == 1  # x=4..7 overlap region -> sprite at smaller X


def test_ten_sprites_per_line_limit(gb: GameBoy) -> None:
    load_tile(gb, 2, SOLID_1)
    for slot in range(11):
        place_sprite(gb, slot, 16, 8 + slot * 8, 2)
    gb.write(0xFF40, 0x93)
    gb.run_frames(2)
    row = gb.shades()[0]
    assert (row[0:80] == 1).all()
    assert (row[80:88] == 0).all()  # the 11th is dropped


def test_8x16_sprites(gb: GameBoy) -> None:
    load_tile(gb, 4, SOLID_1)
    load_tile(gb, 5, SOLID_2)
    place_sprite(gb, 0, 16, 8, 5)  # index is masked to the even tile (4)
    gb.write(0xFF40, 0x97)
    gb.run_frames(2)
    assert gb.shades()[0, 0] == 1 and gb.shades()[8, 0] == 2


def test_oam_dma_copies_160_bytes(gb: GameBoy) -> None:
    for i in range(160):
        gb.write(0xC000 + i, i)
    gb.write(0xFF46, 0xC0)
    gb.step(162)
    assert gb.read(0xFE00) == 0 and gb.read(0xFE9F) == 159


def test_lcd_off_resets_ly_and_stops_frames(gb: GameBoy) -> None:
    gb.run_frame()
    gb.write(0xFF40, 0x11)
    assert gb.read(0xFF44) == 0
    assert gb.read(0xFF41) & 3 == 0
    gb.run_frame()  # must still return (cycle budget), not hang
    assert gb.read(0xFF44) == 0
    gb.write(0xFF40, 0x91)
    gb.run_frames(2)
    assert gb.frames >= 2


def test_midline_bgp_change_splits_scanline() -> None:
    from gbjit import build_rom

    # Wait for line 0 mode 3, let ~68 pixels render with BGP=0x00, then switch BGP=0xFF.
    code = bytes(
        [
            0x3E,
            0x00,
            0xE0,
            0x47,  # ld a, 0x00; ldh (BGP), a
            0xF0,
            0x44,
            0xFE,
            0x00,
            0x20,
            0xFA,  # wait LY == 0
            0xF0,
            0x41,
            0xE6,
            0x03,
            0xFE,
            0x03,
            0x20,
            0xF8,  # wait STAT mode == 3
        ]
        + [0x00] * 16  # 64 dots into mode 3
        + [
            0x3E,
            0xFF,
            0xE0,
            0x47,  # ld a, 0xFF; ldh (BGP), a
            0x18,
            0xFE,  # jr $
        ]
    )
    gb = GameBoy(build_rom(code))
    gb.run_frame()
    row = gb.shades()[0]
    assert (row[:100] == 0).all()
    assert (row[140:] == 3).all()
