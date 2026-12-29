"""PPU timeline: modes, LY/STAT edges, VRAM/OAM locking and mode 3 length."""

from __future__ import annotations

import pytest

from gbjit import GameBoy, build_rom
from gbjit.ppu import P_DRAW, P_HBLANK, P_OAM, ppu_set_next
from gbjit.state import PPU_CLOCK, PPU_M3LEN, PPU_PHASE

NOPS = b"\x00" * 64 + b"\x18\xfe"


def machine(code: bytes = NOPS) -> GameBoy:
    gb = GameBoy(build_rom(code))
    gb.set_reg("PC", 0x0150)
    return gb


def lcd_on(gb: GameBoy, lcdc: int = 0x91) -> None:
    gb.write(0xFF40, 0x11)  # off
    gb.write(0xFF40, lcdc)  # on: the PPU starts at the next dot


def sample(gb: GameBoy, cycles: int):
    """(STAT, LY) every four cycles for ``cycles`` cycles, from the next machine cycle."""
    out = []
    for _ in range(cycles // 4):
        gb.set_reg("PC", 0x0150)  # a nop
        gb.cpu_only_step()
        out.append((gb.read(0xFF41), gb.read(0xFF44)))
    return out


def test_first_line_after_lcd_on_has_no_mode_2():
    gb = machine()
    gb.write(0xFF45, 0xFF)  # keep LYC out of the way
    lcd_on(gb)
    modes = [stat & 3 for stat, _ in sample(gb, 460)]
    # Each sample is taken after one 4-cycle nop, so index i is dot 4*(i+1).
    assert set(modes[:19]) == {0}  # dots 4..76: mode 0 where mode 2 would be
    assert set(modes[20:62]) == {3}  # dots 84..248
    assert set(modes[63:112]) == {0}  # hblank until the next line


def test_ly_changes_four_dots_before_the_next_line_and_mode_2_follows():
    gb = machine()
    gb.write(0xFF45, 0xFF)
    lcd_on(gb)
    samples = sample(gb, 480)
    ly = [ly for _, ly in samples]
    first_one = ly.index(1)
    assert 4 * (first_one + 1) == 452  # LY reads 1 at dot 452 of the first line
    stat_at = {4 * (i + 1): stat for i, (stat, _) in enumerate(samples)}
    assert stat_at[452] & 3 == 0  # still mode 0 for the first dots of line 1
    assert stat_at[460] & 3 == 2  # mode 2 once the line proper begins


def test_ly_equals_lyc_flag_is_clear_for_four_dots_after_ly_changes():
    gb = machine()
    gb.write(0xFF45, 1)
    lcd_on(gb)
    samples = sample(gb, 480)
    stat_at = {4 * (i + 1): stat for i, (stat, _) in enumerate(samples)}
    assert not stat_at[452] & 4  # LY is 1 but the comparison has not run yet
    assert stat_at[460] & 4


def test_lyc_flag_and_interrupt_line_survive_turning_the_lcd_off():
    gb = machine()
    gb.write(0xFF45, 0)
    gb.write(0xFF41, 0x40)  # LYC=LY interrupt enabled
    lcd_on(gb)
    assert gb.read(0xFF41) & 4  # LY=0=LYC
    gb.write(0xFF0F, 0)
    gb.write(0xFF40, 0x11)  # off
    assert gb.read(0xFF41) & 4  # flag retained while the comparison clock is stopped
    gb.write(0xFF40, 0x91)  # back on with the same LY and LYC
    assert not gb.read(0xFF0F) & 2  # no new rising edge, so no interrupt


def test_lyc_write_while_off_does_not_update_the_flag():
    gb = machine()
    gb.write(0xFF45, 0)
    lcd_on(gb)
    gb.write(0xFF40, 0x11)
    gb.write(0xFF45, 5)
    assert gb.read(0xFF41) & 4  # still the stale result for LYC=0


def forced(gb: GameBoy, phase: int, clock: int = 0, ly: int = 10) -> None:
    gb.write(0xFF40, 0x91)
    gb.s[PPU_PHASE] = phase
    gb.s[PPU_CLOCK] = clock
    gb.s[PPU_M3LEN] = 172
    gb.mem[0xFF44] = ly
    ppu_set_next(gb.s)


@pytest.mark.parametrize(
    ("phase", "clock", "vram_read", "oam_read"),
    [
        (P_OAM, 10, True, False),  # OAM scan: VRAM free, OAM locked
        (P_OAM, 76, False, False),  # VRAM read lock starts four dots early
        (P_DRAW, 0, False, False),
        (P_HBLANK, 0, True, True),
    ],
)
def test_cpu_reads_see_ff_while_locked(phase, clock, vram_read, oam_read):
    for addr, free in ((0x8000, vram_read), (0xFE00, oam_read)):
        gb = machine(bytes([0x7E]))  # ld a,(hl)
        gb.set_reg("HL", addr)
        gb.mem[addr] = 0x5A
        forced(gb, phase, clock)
        gb.cpu_only_step()
        assert gb.reg("A") == (0x5A if free else 0xFF), (hex(addr), phase, clock)


def test_cpu_writes_are_dropped_while_drawing_but_pass_in_the_oam_to_draw_gap():
    for phase, clock, vram_ok, oam_ok in (
        (P_DRAW, 0, False, False),
        (P_OAM, 74, True, True),  # +4 M1 = dot 78, inside the 4-dot gap before drawing
        (P_OAM, 20, True, False),
        (P_HBLANK, 0, True, True),
    ):
        for addr, ok in ((0x8000, vram_ok), (0xFE00, oam_ok)):
            gb = machine(bytes([0x77]))  # ld (hl),a
            gb.set_reg("HL", addr)
            gb.set_reg("A", 0x33)
            forced(gb, phase, clock)
            gb.cpu_only_step()
            assert gb.mem[addr] == (0x33 if ok else 0), (hex(addr), phase, clock)


def test_everything_is_accessible_with_the_lcd_off():
    gb = machine(bytes([0x7E]))
    gb.write(0xFF40, 0x11)
    gb.set_reg("HL", 0x8000)
    gb.mem[0x8000] = 0x77
    gb.cpu_only_step()
    assert gb.reg("A") == 0x77


def mode3_length(gb: GameBoy, line: int) -> int:
    """Run until the PPU starts drawing ``line`` and report its mode 3 length."""
    for _ in range(40000):
        gb.cpu_only_step()
        gb.set_reg("PC", 0x0150)
        if gb.s[PPU_PHASE] == P_DRAW and gb.read(0xFF44) == line:
            return int(gb.s[PPU_M3LEN])
    raise AssertionError("never reached drawing")


def place_sprites(gb: GameBoy, line: int, xs: list[int]) -> None:
    for i, x in enumerate(xs):
        for j, byte in enumerate((line + 16, x, 0, 0)):
            gb.mem[0xFE00 + i * 4 + j] = byte


@pytest.mark.parametrize(
    ("scx", "xs", "expected"),
    [
        (0, [], 172),
        (3, [], 175),
        (7, [], 179),
        (0, [0], 172 + 11 - 3),
        (0, [4], 172 + 7 - 3),
        (0, [0, 0], 172 + 17 - 3),  # same tile: 6 for the second
        (0, [0, 8], 172 + 22 - 3),  # different tiles: full cost each
        (0, [168], 172),  # off the right edge: never fetched
        (0, [0] * 10, 172 + 65 - 3),
        (0, [0] * 12, 172 + 65 - 3),  # only ten sprites are drawn per line
    ],
)
def test_mode_3_length_grows_with_scroll_and_sprites(scx, xs, expected):
    gb = machine()
    gb.write(0xFF43, scx)
    place_sprites(gb, 20, xs)
    lcd_on(gb, 0x93)
    assert mode3_length(gb, 20) == expected


def test_sprites_do_not_lengthen_mode_3_when_disabled():
    gb = machine()
    place_sprites(gb, 20, [0] * 5)
    lcd_on(gb, 0x91)  # LCDC bit 1 clear
    assert mode3_length(gb, 20) == 172


def test_stat_mode_2_source_also_fires_when_vblank_starts():
    gb = machine()
    gb.write(0xFF41, 0x20)  # only the mode-2 (OAM) source
    lcd_on(gb)
    gb.write(0xFF0F, 0)
    hits = []
    for _ in range(40000):
        gb.cpu_only_step()
        gb.set_reg("PC", 0x0150)
        if gb.read(0xFF0F) & 2:
            hits.append(gb.read(0xFF44))
            gb.write(0xFF0F, 0)
        if gb.read(0xFF44) == 146:
            break
    assert 144 in hits  # fired for the start of VBlank, not just for visible lines
