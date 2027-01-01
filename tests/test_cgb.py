"""Full Game Boy Color (CGB) feature tests."""

from __future__ import annotations

from gbjit import GameBoy, build_rom

SPIN = b"\x18\xfe"


def cgb(code: bytes = SPIN, *, cgb_only: bool = True, cgb_supported: bool = False) -> GameBoy:
    gb = GameBoy(build_rom(code, cgb_only=cgb_only, cgb_supported=cgb_supported))
    gb.set_reg("PC", 0x0150)
    return gb


def set_bg_color(gb: GameBoy, pal: int, idx: int, rgb555: int) -> None:
    gb.write(0xFF68, 0x80 | (pal * 8 + idx * 2))
    gb.write(0xFF69, rgb555 & 0xFF)
    gb.write(0xFF69, (rgb555 >> 8) & 0xFF)


def set_obj_color(gb: GameBoy, pal: int, idx: int, rgb555: int) -> None:
    gb.write(0xFF6A, 0x80 | (pal * 8 + idx * 2))
    gb.write(0xFF6B, rgb555 & 0xFF)
    gb.write(0xFF6B, (rgb555 >> 8) & 0xFF)


def test_cgb_enhanced_cartridge_boots_in_cgb_mode() -> None:
    gb = cgb(cgb_only=False, cgb_supported=True)
    assert gb.reg("A") == 0x11
    assert gb.cartridge.cgb_supported
    assert not gb.cartridge.cgb_only


def test_vram_banking_isolates_banks_0_and_1() -> None:
    gb = cgb()
    gb.write(0xFF40, 0x11)  # LCD off for unrestricted VRAM access
    gb.write(0xFF4F, 0)
    gb.write(0x8000, 0xAA)
    gb.write(0xFF4F, 1)
    assert gb.read(0xFF4F) == 0xFF
    assert gb.read(0x8000) == 0x00
    gb.write(0x8000, 0x55)
    gb.write(0xFF4F, 0)
    assert gb.read(0xFF4F) == 0xFE
    assert gb.read(0x8000) == 0xAA


def test_wram_banking_and_echo_ram() -> None:
    gb = cgb()
    gb.write(0xC000, 0x11)  # bank 0
    gb.write(0xFF70, 0)  # 0 maps to bank 1
    assert gb.read(0xFF70) == 0xF9
    gb.write(0xD000, 0x22)
    gb.write(0xFF70, 3)
    assert gb.read(0xFF70) == 0xFB
    assert gb.read(0xD000) == 0x00
    gb.write(0xD000, 0x33)
    assert gb.read(0xF000) == 0x33  # echo RAM mirrors active bank
    gb.write(0xFF70, 1)
    assert gb.read(0xD000) == 0x22


def test_cgb_bg_palettes_vram_bank1_tile_and_flip() -> None:
    gb = cgb()
    gb.write(0xFF40, 0x11)  # LCD off
    # Palette 2, color 1 = pure red (rgb555 = 0x001F -> R=255, G=0, B=0)
    set_bg_color(gb, 2, 1, 0x001F)
    # Put tile 1 in VRAM bank 1 with top-left pixel = color 1 (0x80, 0x00)
    gb.write(0xFF4F, 1)
    gb.write(0x8010, 0x80)
    gb.write(0x8011, 0x00)
    # Map entry (0,0): bank 0 tile = 1, bank 1 attr = palette 2 | bank 1 (0x08) | X-flip (0x20)
    gb.write(0xFF4F, 0)
    gb.write(0x9800, 1)
    gb.write(0xFF4F, 1)
    gb.write(0x9800, 0x28 | 0x02)
    gb.write(0xFF40, 0x91)  # LCD on
    gb.run_frames(2)
    rgb = gb.rgb()
    # X-flip moves the top-left pixel of the 8x8 tile to x=7
    assert tuple(rgb[0, 7]) == (255, 0, 0)
    assert tuple(rgb[0, 0]) == (255, 255, 255)  # default palette color 0


def test_cgb_oam_priority_vs_opri_and_bg_priority() -> None:
    gb = cgb()
    gb.write(0xFF40, 0x11)
    set_bg_color(gb, 0, 1, 0x03E0)  # green
    set_obj_color(gb, 1, 1, 0x001F)  # red
    set_obj_color(gb, 2, 1, 0x7C00)  # blue
    # Solid color-1 tile at index 1
    gb.write(0xFF4F, 0)
    for row in range(8):
        gb.write(0x8010 + row * 2, 0xFF)
    # Sprite 0 (OAM 0) at x=12 (blue, pal 2); Sprite 1 (OAM 1) at x=8 (red, pal 1)
    for i, b in enumerate((16, 12, 1, 0x02)):
        gb.write(0xFE00 + i, b)
    for i, b in enumerate((16, 8, 1, 0x01)):
        gb.write(0xFE04 + i, b)
    gb.write(0xFF6C, 0)  # CGB OAM-index priority: sprite 0 wins overlap (x=4..7)
    gb.write(0xFF40, 0x93)
    gb.run_frames(2)
    assert tuple(gb.rgb()[0, 4]) == (0, 0, 255)

    # Enable BG-to-OAM priority on tile (0,0) with color 1
    gb.write(0xFF40, 0x11)
    gb.write(0x9800, 1)
    gb.write(0xFF4F, 1)
    gb.write(0x9800, 0x80)
    gb.write(0xFF40, 0x93)  # LCDC bit 0 = 1 -> BG wins
    gb.run_frames(2)
    assert tuple(gb.rgb()[0, 4]) == (0, 255, 0)
    # Clearing LCDC bit 0 in CGB mode removes BG priority over sprites
    gb.write(0xFF40, 0x92)
    gb.run_frames(2)
    assert tuple(gb.rgb()[0, 4]) == (0, 0, 255)


def test_cgb_gdma_and_hblank_dma() -> None:
    gb = cgb()
    gb.write(0xFF40, 0x11)
    # Fill WRAM bank 2 at $D000..$D01F with 0x5A
    gb.write(0xFF70, 2)
    for i in range(32):
        gb.write(0xD000 + i, 0x5A)
    # GDMA 2 blocks (32 bytes) from $D000 to VRAM bank 1 $8200
    gb.write(0xFF4F, 1)
    gb.write(0xFF51, 0xD0)
    gb.write(0xFF52, 0x00)
    gb.write(0xFF53, 0x82)
    gb.write(0xFF54, 0x00)
    gb.write(0xFF55, 0x01)  # 2 blocks, GDMA
    assert gb.read(0xFF55) == 0xFF
    assert gb.read(0x8200) == 0x5A and gb.read(0x821F) == 0x5A

    # HBlank DMA 2 blocks from $D000 to VRAM bank 0 $8400
    gb.write(0xFF4F, 0)
    gb.write(0xFF51, 0xD0)
    gb.write(0xFF52, 0x00)
    gb.write(0xFF53, 0x84)
    gb.write(0xFF54, 0x00)
    gb.write(0xFF55, 0x81)  # 2 blocks, HBlank DMA
    assert gb.read(0xFF55) == 0x01
    gb.write(0xFF40, 0x91)  # LCD on
    gb.run_frame()
    assert gb.read(0xFF55) == 0xFF
    gb.write(0xFF40, 0x11)
    assert gb.read(0x8400) == 0x5A and gb.read(0x841F) == 0x5A
