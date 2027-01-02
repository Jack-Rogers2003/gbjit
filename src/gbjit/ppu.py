"""Pixel-by-pixel Game Boy PPU.

During Mode 3 (drawing), pixels are emitted one dot at a time as ``PPU_CLOCK``
advances, reading ``LCDC``, ``SCX``, ``SCY``, ``BGP``, ``OBP0``, ``OBP1``,
``WX`` and ``WY`` live at each pixel's dot so mid-line raster effects work.
Outside Mode 3, ``ppu_step`` still jumps straight to the next phase edge.

The framebuffer holds *shade indices* (0-3) after palette lookup; mapping to
RGB happens outside the core with a four-entry LUT.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._jit import i64, jit, jit_inline
from .state import (
    BGP_PAL_BASE,
    CGB,
    FB_BASE,
    FB_RGB_BASE,
    FRAME_READY,
    FRAMES,
    HDMA_ACTIVE,
    HDMA_PENDING,
    OBP_PAL_BASE,
    PPU_CLOCK,
    PPU_DRAW_DOT,
    PPU_M3LEN,
    PPU_MODE,
    PPU_NEXT,
    PPU_NSPR,
    PPU_PHASE,
    PPU_PIXEL,
    PPU_SPR_CURSOR,
    PPU_SPR_LAST_TILE,
    PPU_SPR_PEN_REM,
    PPU_VBLANK_M2,
    PPU_WIN_ACTIVE,
    PPU_WIN_PEN_REM,
    PPU_WIN_X,
    SPR_LIST,
    STAT_LINE,
    VRAM1_BASE,
    WIN_LINE,
)

NEVER = 1 << 40  # sentinel: LCD off, the PPU never needs attention

# Edge positions are measured in dots from the start of the line and were
# calibrated against the Mooneye PPU test ROMs: mode 3 lasts 172 dots plus
# scroll and sprite penalties, and LY changes at dot 452.
M3_BASE = 172
LY_CHANGE_DOT = 452
SPRITE_PENALTY_OFFSET = 3  # fixed fudge on the summed sprite penalties (calibrated)

# The line is a sequence of phases. LY changes a few dots *before* the line
# ends, which is why the end of every line is a phase of its own.
P_OAM = 0  # mode 2, 80 dots
P_DRAW = 1  # mode 3, 172+ dots (pixel-by-pixel)
P_HBLANK = 2  # mode 0, until four dots before the end of the line
P_HBLANK_B = 3  # mode 0, last four dots: LY already shows the next line
P_VBLANK = 4  # mode 1
P_VBLANK_B = 5
P_PRELUDE = 6  # first line after LCD on: mode 0 where mode 2 would be
P_VBLANK_153_A = 7  # line 153 dots 0..3: LY=153, LY=LYC active
P_VBLANK_153_B = 8  # line 153 dots 4..7: LY=0, LY=LYC comparison gap
P_VBLANK_0 = 9  # line 153 dots 8..455: LY=0, LY=LYC active


@jit
def phase_length(s: NDArray[np.int64]) -> int:
    phase = int(s[PPU_PHASE])
    if phase in (P_OAM, P_PRELUDE):
        return 80
    if phase == P_DRAW:
        return int(s[PPU_M3LEN])
    if phase == P_HBLANK:
        return LY_CHANGE_DOT - 80 - int(s[PPU_M3LEN])
    if phase == P_VBLANK:
        return LY_CHANGE_DOT
    if phase == P_VBLANK_0:
        return 456 - (456 - LY_CHANGE_DOT) * 2
    return 456 - LY_CHANGE_DOT  # HBLANK_B, VBLANK_B, VBLANK_153_A, VBLANK_153_B


@jit
def ppu_set_next(s: NDArray[np.int64]) -> None:
    if int(s[PPU_PHASE]) == P_DRAW:
        # Advance pixel-by-pixel on every ppu_step during Mode 3.
        s[PPU_NEXT] = int(s[PPU_CLOCK]) + 1
    else:
        s[PPU_NEXT] = phase_length(s)


@jit
def update_stat(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    """Refresh STAT mode/coincidence bits and raise the STAT interrupt on a
    rising edge of the combined interrupt line ("STAT blocking")."""
    ly = i64(m[0xFF44])
    stat = i64(m[0xFF41])
    mode = int(s[PPU_MODE])
    phase = int(s[PPU_PHASE])
    # The LY=LYC comparison restarts four dots after LY changes.
    comparing = phase != P_HBLANK_B and phase != P_VBLANK_B and phase != P_VBLANK_153_B
    coincidence = comparing and ly == i64(m[0xFF45])
    if not comparing:
        coincidence = False
    stat = (stat & 0x78) | 0x80 | mode
    if coincidence:
        stat |= 0x04
    m[0xFF41] = stat
    # Which STAT sources are enabled *and* currently active?
    mode_source = (0x08, 0x10, 0x20, 0)[mode] if mode < 3 else 0
    line = (stat & mode_source) != 0 or (coincidence and (stat & 0x40) != 0)
    if s[PPU_VBLANK_M2] and (stat & 0x20):
        line = True  # the OAM source also fires at the first moment of line 144
    if line and not s[STAT_LINE]:
        m[0xFF0F] = i64(m[0xFF0F]) | 0x02
    s[STAT_LINE] = 1 if line else 0


@jit
def lcd_off(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    m[0xFF44] = 0
    s[PPU_CLOCK] = 0
    s[PPU_MODE] = 0
    s[WIN_LINE] = 0
    s[PPU_PIXEL] = 0
    s[PPU_WIN_ACTIVE] = 0
    # The LY=LYC flag and the STAT interrupt line keep their state while the
    # PPU is off: the comparison clock is not running.
    m[0xFF41] = (i64(m[0xFF41]) & 0x7C) | 0x80
    s[PPU_NEXT] = NEVER


@jit
def lcd_on(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    m[0xFF44] = 0
    s[PPU_CLOCK] = 0
    s[PPU_PHASE] = P_PRELUDE  # line 0 skips OAM scan and starts in mode 0
    s[PPU_MODE] = 0
    s[WIN_LINE] = 0
    s[PPU_PIXEL] = 0
    s[PPU_WIN_ACTIVE] = 0
    ppu_set_next(s)
    update_stat(m, s)


@jit
def _tile_color(
    m: NDArray[np.uint8],
    map_base: int,
    map_y: int,
    map_x: int,
    unsigned: bool,
    bank: int,
    x_flip: bool,
    y_flip: bool,
) -> int:
    row_addr = map_base + (map_y >> 3) * 32
    tile = i64(m[row_addr + ((map_x & 0xFF) >> 3)])
    base = VRAM1_BASE if bank else 0x8000
    taddr = base + tile * 16 if unsigned else base + 0x1000 + ((tile ^ 0x80) - 0x80) * 16
    fine_y = (7 - (map_y & 7)) if y_flip else (map_y & 7)
    lo = i64(m[taddr + fine_y * 2])
    hi = i64(m[taddr + fine_y * 2 + 1])
    sh = (map_x & 7) if x_flip else (7 - (map_x & 7))
    return (((hi >> sh) & 1) << 1) | ((lo >> sh) & 1)


@jit
def _write_cgb_rgb(
    m: NDArray[np.uint8], idx: int, pal_base: int, pal_idx: int, color_idx: int
) -> None:
    p = pal_base + pal_idx * 8 + color_idx * 2
    rgb555 = i64(m[p]) | (i64(m[p + 1]) << 8)
    r5 = rgb555 & 0x1F
    g5 = (rgb555 >> 5) & 0x1F
    b5 = (rgb555 >> 10) & 0x1F
    off = FB_RGB_BASE + idx * 3
    m[off] = (r5 << 3) | (r5 >> 2)
    m[off + 1] = (g5 << 3) | (g5 >> 2)
    m[off + 2] = (b5 << 3) | (b5 >> 2)


@jit
def _emit_pixel_cgb(m: NDArray[np.uint8], s: NDArray[np.int64], ly: int, x: int, lcdc: int) -> None:
    """Render a single pixel ``x`` on scanline ``ly`` in CGB mode."""
    unsigned = (lcdc & 0x10) != 0
    bg_c = 0
    bg_pal = 0
    bg_prio = 0

    use_win = False
    if (lcdc & 0x20) != 0 and ly >= i64(m[0xFF4A]):
        wx = i64(m[0xFF4B]) - 7
        if s[PPU_WIN_ACTIVE] or x >= wx:
            use_win = True

    if use_win:
        map_base = 0x9C00 if (lcdc & 0x40) else 0x9800
        map_y = int(s[WIN_LINE])
        map_x = int(s[PPU_WIN_X])
        s[PPU_WIN_X] = map_x + 1
    else:
        map_base = 0x9C00 if (lcdc & 0x08) else 0x9800
        map_y = (ly + i64(m[0xFF42])) & 0xFF
        map_x = (x + i64(m[0xFF43])) & 0xFF

    attr = i64(m[VRAM1_BASE + (map_base - 0x8000) + (map_y >> 3) * 32 + ((map_x & 0xFF) >> 3)])
    bg_pal = attr & 7
    bg_prio = (attr >> 7) & 1
    bg_c = _tile_color(
        m, map_base, map_y, map_x, unsigned, (attr >> 3) & 1, (attr & 0x20) != 0, (attr & 0x40) != 0
    )

    out_pal_base = BGP_PAL_BASE
    out_pal = bg_pal
    out_c = bg_c

    if lcdc & 0x02:
        n = int(s[PPU_NSPR])
        if n > 0:
            height = 16 if (lcdc & 0x04) else 8
            for k in range(n):
                oam = 0xFE00 + i64(m[SPR_LIST + k]) * 4
                sx = i64(m[oam + 1]) - 8
                if x < sx or x >= sx + 8:
                    continue
                sy = i64(m[oam]) - 16
                row = ly - sy
                if row < 0 or row >= height:
                    continue
                tile = i64(m[oam + 2])
                sattr = i64(m[oam + 3])
                if sattr & 0x40:
                    row = height - 1 - row
                if height == 16:
                    tile &= 0xFE
                tbase = VRAM1_BASE if (sattr & 0x08) else 0x8000
                taddr = tbase + tile * 16 + row * 2
                lo = i64(m[taddr])
                hi = i64(m[taddr + 1])
                bit = (x - sx) if (sattr & 0x20) else (7 - (x - sx))
                sp_c = (((hi >> bit) & 1) << 1) | ((lo >> bit) & 1)
                if sp_c == 0:
                    continue
                bg_wins = (lcdc & 0x01) != 0 and bg_c != 0 and (bg_prio != 0 or (sattr & 0x80) != 0)
                if not bg_wins:
                    out_pal_base = OBP_PAL_BASE
                    out_pal = sattr & 7
                    out_c = sp_c
                break

    idx = ly * 160 + x
    m[FB_BASE + idx] = out_c
    _write_cgb_rgb(m, idx, out_pal_base, out_pal, out_c)


@jit
def _emit_pixel(m: NDArray[np.uint8], s: NDArray[np.int64], ly: int, x: int) -> None:
    """Render a single pixel ``x`` on scanline ``ly`` using live registers."""
    lcdc = i64(m[0xFF40])
    if s[CGB]:
        _emit_pixel_cgb(m, s, ly, x, lcdc)
        return

    bgp = i64(m[0xFF47])
    unsigned = (lcdc & 0x10) != 0

    bg_c = 0
    shade = 0

    if lcdc & 0x01:
        use_win = False
        if (lcdc & 0x20) != 0 and ly >= i64(m[0xFF4A]):
            wx = i64(m[0xFF4B]) - 7
            if s[PPU_WIN_ACTIVE] or x >= wx:
                use_win = True

        if use_win:
            map_base = 0x9C00 if (lcdc & 0x40) else 0x9800
            wl = int(s[WIN_LINE])
            wx_px = int(s[PPU_WIN_X])
            bg_c = _tile_color(m, map_base, wl, wx_px, unsigned, 0, False, False)
            s[PPU_WIN_X] = wx_px + 1
        else:
            scx = i64(m[0xFF43])
            scy = i64(m[0xFF42])
            map_base = 0x9C00 if (lcdc & 0x08) else 0x9800
            bg_c = _tile_color(
                m, map_base, (ly + scy) & 0xFF, (x + scx) & 0xFF, unsigned, 0, False, False
            )

        shade = (bgp >> (bg_c * 2)) & 3

    if lcdc & 0x02:
        n = int(s[PPU_NSPR])
        if n > 0:
            height = 16 if (lcdc & 0x04) else 8
            for k in range(n):
                oam = 0xFE00 + i64(m[SPR_LIST + k]) * 4
                sx = i64(m[oam + 1]) - 8
                if x < sx or x >= sx + 8:
                    continue
                sy = i64(m[oam]) - 16
                row = ly - sy
                if row < 0 or row >= height:
                    continue
                tile = i64(m[oam + 2])
                attr = i64(m[oam + 3])
                if attr & 0x40:
                    row = height - 1 - row
                if height == 16:
                    tile &= 0xFE
                taddr = 0x8000 + tile * 16 + row * 2
                lo = i64(m[taddr])
                hi = i64(m[taddr + 1])
                bit = (x - sx) if (attr & 0x20) else (7 - (x - sx))
                sp_c = (((hi >> bit) & 1) << 1) | ((lo >> bit) & 1)
                if sp_c == 0:
                    continue
                if not ((attr & 0x80) and bg_c != 0):
                    pal = i64(m[0xFF49]) if (attr & 0x10) else i64(m[0xFF48])
                    shade = (pal >> (sp_c * 2)) & 3
                break

    m[FB_BASE + ly * 160 + x] = shade


@jit
def _draw_until(
    m: NDArray[np.uint8], s: NDArray[np.int64], target_clk: int, flush_all: bool
) -> None:
    """Advance Mode 3 pixel-by-pixel up to ``target_clk`` (or all 160 pixels)."""
    ly = i64(m[0xFF44])
    x = int(s[PPU_PIXEL])
    draw_dot = int(s[PPU_DRAW_DOT])
    nspr = int(s[PPU_NSPR])
    spr_cur = int(s[PPU_SPR_CURSOR])
    pen_rem = int(s[PPU_SPR_PEN_REM])
    win_pen_rem = int(s[PPU_WIN_PEN_REM])
    last_tile = int(s[PPU_SPR_LAST_TILE])

    while x < 160:
        lcdc = i64(m[0xFF40])
        if pen_rem > 0 and (lcdc & 0x02) != 0:
            scx = i64(m[0xFF43])
            for k in range(nspr):
                if spr_cur & (1 << k):
                    continue
                x_oam = i64(m[0xFE00 + i64(m[SPR_LIST + k]) * 4 + 1])
                if x_oam - 8 <= x:
                    first_stall = spr_cur == 0
                    spr_cur |= 1 << k
                    if x_oam < 168:
                        tile = (x_oam - 8 + scx) >> 3
                        if tile != last_tile:
                            stall = 11 - min(5, (x_oam + scx) & 7)
                            last_tile = tile
                        else:
                            stall = 6
                        if first_stall:
                            stall = max(0, stall - SPRITE_PENALTY_OFFSET)
                        if stall > pen_rem:
                            stall = pen_rem
                        draw_dot += stall
                        pen_rem -= stall

        if (
            s[PPU_WIN_ACTIVE] == 0
            and (lcdc & 0x20) != 0
            and (s[CGB] != 0 or (lcdc & 0x01) != 0)
            and ly >= i64(m[0xFF4A])
        ):
            wx = i64(m[0xFF4B]) - 7
            if x >= wx:
                s[PPU_WIN_ACTIVE] = 1
                s[PPU_WIN_X] = x - wx
                draw_dot += 6
                if win_pen_rem > 0:
                    win_pen_rem = 0
                else:
                    s[PPU_M3LEN] += 6

        if not flush_all and target_clk < draw_dot:
            break

        _emit_pixel(m, s, ly, x)
        x += 1
        draw_dot += 1

    if x >= 160 and win_pen_rem > 0:
        s[PPU_M3LEN] -= win_pen_rem
        win_pen_rem = 0

    s[PPU_PIXEL] = x
    s[PPU_DRAW_DOT] = draw_dot
    s[PPU_SPR_CURSOR] = spr_cur
    s[PPU_SPR_PEN_REM] = pen_rem
    s[PPU_WIN_PEN_REM] = win_pen_rem
    s[PPU_SPR_LAST_TILE] = last_tile


@jit
def _sprite_key(m: NDArray[np.uint8], idx: int) -> int:
    return i64(m[0xFE00 + idx * 4 + 1]) * 64 + idx


@jit
def _scan_sprites(m: NDArray[np.uint8], s: NDArray[np.int64], ly: int, height: int) -> int:
    """Select the (up to ten) sprites on this line in OAM order, then sort them
    by X, ties by OAM index (DMG priority). Returns how many were selected."""
    n = 0
    for oi in range(40):
        top = i64(m[0xFE00 + oi * 4]) - 16
        if top <= ly < top + height:
            m[SPR_LIST + n] = oi
            n += 1
            if n == 10:
                break
    if s[CGB] == 0 or (i64(m[0xFF6C]) & 1) != 0:
        for i in range(1, n):
            v = i64(m[SPR_LIST + i])
            kv = _sprite_key(m, v)
            j = i - 1
            while j >= 0 and _sprite_key(m, i64(m[SPR_LIST + j])) > kv:
                m[SPR_LIST + j + 1] = m[SPR_LIST + j]
                j -= 1
            m[SPR_LIST + j + 1] = v
    return n


@jit
def _sprite_penalty(m: NDArray[np.uint8], n: int, scx: int) -> int:
    """Extra dots the sprites add to mode 3. The first sprite on a background
    tile waits for that tile's fetch (up to 5 dots) and every sprite costs 6;
    sprites at X >= 168 are never fetched."""
    total = 0
    last_tile = -100
    for k in range(n):
        x = i64(m[0xFE00 + i64(m[SPR_LIST + k]) * 4 + 1])
        if x >= 168:
            continue
        tile = (x - 8 + scx) >> 3
        if tile != last_tile:
            total += 11 - min(5, (x + scx) & 7)
            last_tile = tile
        else:
            total += 6
    return max(0, total - SPRITE_PENALTY_OFFSET) if total else 0


@jit
def _enter_draw(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    """Mode 3 starts. Its length grows with the scroll position and with the
    sprites on the line."""
    s[PPU_PHASE] = P_DRAW
    s[PPU_MODE] = 3
    scx = i64(m[0xFF43])
    fine_scx = scx & 7
    length = M3_BASE + fine_scx
    lcdc = i64(m[0xFF40])
    ly = i64(m[0xFF44])
    n = 0
    pen = 0
    if lcdc & 0x02:
        n = _scan_sprites(m, s, ly, 16 if (lcdc & 0x04) else 8)
        pen = _sprite_penalty(m, n, scx)
        length += pen
    win_pen = 0
    if (
        (lcdc & 0x20) != 0
        and (s[CGB] != 0 or (lcdc & 0x01) != 0)
        and ly >= i64(m[0xFF4A])
        and i64(m[0xFF4B]) <= 166
    ):
        win_pen = 6
        length += 6
    s[PPU_NSPR] = n
    s[PPU_M3LEN] = length
    s[PPU_PIXEL] = 0
    s[PPU_DRAW_DOT] = 12 + fine_scx
    s[PPU_WIN_ACTIVE] = 0
    s[PPU_WIN_X] = 0
    s[PPU_WIN_PEN_REM] = win_pen
    s[PPU_SPR_CURSOR] = 0
    s[PPU_SPR_LAST_TILE] = -100
    s[PPU_SPR_PEN_REM] = pen


@jit
def ppu_advance(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    """Slow path: advance pixel-by-pixel in Mode 3 and cross phase edges."""
    changed = False
    s[PPU_VBLANK_M2] = 0
    while True:
        phase = int(s[PPU_PHASE])
        clk = int(s[PPU_CLOCK])
        need = phase_length(s)
        if phase == P_DRAW:
            _draw_until(m, s, clk, clk >= need)
        if clk < need:
            break
        s[PPU_CLOCK] = clk - need
        changed = True
        if phase in (P_OAM, P_PRELUDE):
            _enter_draw(m, s)
        elif phase == P_DRAW:
            if s[PPU_WIN_ACTIVE]:
                s[WIN_LINE] += 1
            if s[HDMA_ACTIVE]:
                s[HDMA_PENDING] = 1
            s[PPU_PHASE] = P_HBLANK
            s[PPU_MODE] = 0
        elif phase == P_HBLANK:
            m[0xFF44] = i64(m[0xFF44]) + 1
            s[PPU_PHASE] = P_HBLANK_B
        elif phase == P_HBLANK_B:
            if i64(m[0xFF44]) == 144:
                s[PPU_PHASE] = P_VBLANK
                s[PPU_MODE] = 1
                s[PPU_VBLANK_M2] = 1
                m[0xFF0F] = i64(m[0xFF0F]) | 0x01  # VBlank interrupt
                s[FRAME_READY] = 1
                s[FRAMES] += 1
            else:
                s[PPU_PHASE] = P_OAM
                s[PPU_MODE] = 2
        elif phase == P_VBLANK:
            ly = i64(m[0xFF44]) + 1
            m[0xFF44] = ly
            s[PPU_PHASE] = P_VBLANK_B
        elif phase == P_VBLANK_B:
            if i64(m[0xFF44]) == 0:
                s[PPU_PHASE] = P_OAM
                s[PPU_MODE] = 2
            elif i64(m[0xFF44]) == 153:
                s[PPU_PHASE] = P_VBLANK_153_A
            else:
                s[PPU_PHASE] = P_VBLANK
        elif phase == P_VBLANK_153_A:
            m[0xFF44] = 0
            s[WIN_LINE] = 0
            s[PPU_PHASE] = P_VBLANK_153_B
        elif phase == P_VBLANK_153_B:
            s[PPU_PHASE] = P_VBLANK_0
        else:  # P_VBLANK_0
            s[PPU_PHASE] = P_OAM
            s[PPU_MODE] = 2
    ppu_set_next(s)
    if changed:
        update_stat(m, s)


@jit_inline
def ppu_step(m: NDArray[np.uint8], s: NDArray[np.int64], cycles: int) -> None:
    """Fast path, executed after every instruction: one add and one compare.
    ``PPU_NEXT`` is the sentinel ``NEVER`` while the LCD is off."""
    clk = s[PPU_CLOCK] + cycles
    s[PPU_CLOCK] = clk
    if clk >= s[PPU_NEXT]:
        ppu_advance(m, s)


@jit
def vram_read_blocked(m: NDArray[np.uint8], s: NDArray[np.int64]) -> bool:
    """VRAM reads are locked while the PPU draws; the lock starts four dots
    before STAT reports mode 3."""
    if (i64(m[0xFF40]) & 0x80) == 0:
        return False
    phase = int(s[PPU_PHASE])
    return bool(phase == P_DRAW or (phase == P_OAM and s[PPU_CLOCK] >= 76))


@jit
def vram_write_blocked(m: NDArray[np.uint8], s: NDArray[np.int64]) -> bool:
    """VRAM writes are only locked during the drawing phase proper."""
    return (i64(m[0xFF40]) & 0x80) != 0 and int(s[PPU_PHASE]) == P_DRAW


@jit
def oam_read_blocked(m: NDArray[np.uint8], s: NDArray[np.int64]) -> bool:
    """OAM reads are locked from the first dot of a visible line until drawing
    ends."""
    if (i64(m[0xFF40]) & 0x80) == 0:
        return False
    phase = int(s[PPU_PHASE])
    if phase in (P_OAM, P_DRAW):
        return True
    return phase in (P_HBLANK_B, P_VBLANK_B) and i64(m[0xFF44]) < 144


@jit
def oam_write_blocked(m: NDArray[np.uint8], s: NDArray[np.int64]) -> bool:
    """OAM writes are locked a little differently: they pass during the last
    four dots of line setup and in the four-dot gap between OAM scan and drawing."""
    if (i64(m[0xFF40]) & 0x80) == 0:
        return False
    phase = int(s[PPU_PHASE])
    if phase == P_DRAW:
        return True
    return bool(phase == P_OAM and s[PPU_CLOCK] < 76)
