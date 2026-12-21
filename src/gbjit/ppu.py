"""Scanline-based PPU.

A real Game Boy PPU is a dot-by-dot pixel FIFO. This one keeps the correct
*mode timing* (OAM scan -> draw -> HBlank -> VBlank, 456 cycles per line) so
STAT/VBlank interrupts land in the right place, but renders each line in one
shot when the draw phase ends. That keeps the hot loop tiny and branch-light
while still producing correct frames for essentially all DMG software.

The framebuffer holds *shade indices* (0-3) after palette lookup; mapping to
RGB happens outside the core with a four-entry LUT.
"""

from __future__ import annotations

from ._jit import i64, jit, jit_inline
from .state import (
    CLAIM,
    FRAME_READY,
    FRAMES,
    LINE_BG,
    PPU_CLOCK,
    PPU_MODE,
    PPU_NEXT,
    SPR_LIST,
    STAT_LINE,
    WIN_LINE,
)

NEVER = 1 << 40  # sentinel: LCD off, the PPU never needs attention


@jit
def update_stat(m, s):
    """Refresh STAT mode/coincidence bits and raise the STAT interrupt on a
    rising edge of the combined interrupt line ("STAT blocking")."""
    ly = i64(m[0xFF44])
    stat = i64(m[0xFF41])
    mode = int(s[PPU_MODE])
    coincidence = ly == i64(m[0xFF45])
    stat = (stat & 0x78) | 0x80 | mode
    if coincidence:
        stat |= 0x04
    m[0xFF41] = stat
    # Which STAT sources are enabled *and* currently active?
    mode_source = (0x08, 0x10, 0x20, 0)[mode] if mode < 3 else 0
    line = (stat & mode_source) != 0 or (coincidence and (stat & 0x40) != 0)
    if line and not s[STAT_LINE]:
        m[0xFF0F] = i64(m[0xFF0F]) | 0x02
    s[STAT_LINE] = 1 if line else 0


@jit
def lcd_off(m, s):
    m[0xFF44] = 0
    s[PPU_CLOCK] = 0
    s[PPU_MODE] = 0
    s[STAT_LINE] = 0
    s[WIN_LINE] = 0
    m[0xFF41] = i64(m[0xFF41]) & 0x78 | 0x80
    s[PPU_NEXT] = NEVER


@jit
def lcd_on(m, s):
    m[0xFF44] = 0
    s[PPU_CLOCK] = 0
    s[PPU_MODE] = 2
    s[WIN_LINE] = 0
    s[STAT_LINE] = 0
    s[PPU_NEXT] = 80
    update_stat(m, s)


@jit
def _draw_tile_row(m, s, fb, base, row_addr, fine_y, start_px, x0, unsigned, bgp):
    """Draw background/window pixels for one scanline from ``x0`` to the right
    edge. ``start_px`` is the map-space X of pixel ``x0``."""
    x = x0
    px = start_px
    while x < 160:
        tile = i64(m[row_addr + ((px & 0xFF) >> 3)])
        taddr = 0x8000 + tile * 16 if unsigned else 0x9000 + ((tile ^ 0x80) - 0x80) * 16
        lo = i64(m[taddr + fine_y * 2])
        hi = i64(m[taddr + fine_y * 2 + 1])
        bit = px & 7
        while bit < 8 and x < 160:
            sh = 7 - bit
            c = (((hi >> sh) & 1) << 1) | ((lo >> sh) & 1)
            m[LINE_BG + x] = c
            fb[base + x] = (bgp >> (c * 2)) & 3
            x += 1
            px += 1
            bit += 1


@jit
def _sprite_key(m, idx):
    return i64(m[0xFE00 + idx * 4 + 1]) * 64 + idx


@jit
def render_line(m, s, fb):
    ly = i64(m[0xFF44])
    lcdc = i64(m[0xFF40])
    base = ly * 160
    bgp = i64(m[0xFF47])
    unsigned = (lcdc & 0x10) != 0

    # ---- background -------------------------------------------------------
    if lcdc & 0x01:
        scx = i64(m[0xFF43])
        y = (ly + i64(m[0xFF42])) & 0xFF
        map_base = 0x9C00 if (lcdc & 0x08) else 0x9800
        row_addr = map_base + (y >> 3) * 32
        _draw_tile_row(m, s, fb, base, row_addr, y & 7, scx, 0, unsigned, bgp)
    else:
        for x in range(160):
            m[LINE_BG + x] = 0
            fb[base + x] = 0

    # ---- window -----------------------------------------------------------
    if (lcdc & 0x21) == 0x21 and ly >= i64(m[0xFF4A]):
        wx = i64(m[0xFF4B]) - 7
        if wx < 160:
            map_base = 0x9C00 if (lcdc & 0x40) else 0x9800
            wl = int(s[WIN_LINE])
            row_addr = map_base + (wl >> 3) * 32
            x0 = wx if wx > 0 else 0
            _draw_tile_row(m, s, fb, base, row_addr, wl & 7, x0 - wx, x0, unsigned, bgp)
            s[WIN_LINE] = wl + 1

    # ---- sprites ----------------------------------------------------------
    if lcdc & 0x02:
        height = 16 if (lcdc & 0x04) else 8
        n = 0
        for oi in range(40):
            top = i64(m[0xFE00 + oi * 4]) - 16
            if top <= ly < top + height:
                m[SPR_LIST + n] = oi
                n += 1
                if n == 10:
                    break
        # insertion sort: lower X first, ties by OAM index (DMG priority)
        for i in range(1, n):
            v = i64(m[SPR_LIST + i])
            kv = _sprite_key(m, v)
            j = i - 1
            while j >= 0 and _sprite_key(m, i64(m[SPR_LIST + j])) > kv:
                m[SPR_LIST + j + 1] = m[SPR_LIST + j]
                j -= 1
            m[SPR_LIST + j + 1] = v
        if n > 0:
            for x in range(160):
                m[CLAIM + x] = 0
            for k in range(n):
                oam = 0xFE00 + i64(m[SPR_LIST + k]) * 4
                sy = i64(m[oam]) - 16
                sx = i64(m[oam + 1]) - 8
                tile = i64(m[oam + 2])
                attr = i64(m[oam + 3])
                row = ly - sy
                if attr & 0x40:
                    row = height - 1 - row
                if height == 16:
                    tile &= 0xFE
                taddr = 0x8000 + tile * 16 + row * 2
                lo = i64(m[taddr])
                hi = i64(m[taddr + 1])
                pal = i64(m[0xFF49]) if (attr & 0x10) else i64(m[0xFF48])
                for i in range(8):
                    px = sx + i
                    if px < 0 or px >= 160:
                        continue
                    if m[CLAIM + px]:
                        continue
                    bit = i if (attr & 0x20) else 7 - i
                    c = (((hi >> bit) & 1) << 1) | ((lo >> bit) & 1)
                    if c == 0:
                        continue
                    m[CLAIM + px] = 1
                    if (attr & 0x80) and m[LINE_BG + px] != 0:
                        continue
                    fb[base + px] = (pal >> (c * 2)) & 3


@jit
def mode_length(mode):
    if mode == 2:
        return 80
    if mode == 3:
        return 172
    if mode == 0:
        return 204
    return 456


@jit
def ppu_advance(m, s, fb):
    """Slow path: cross one or more mode boundaries."""
    changed = False
    while True:
        mode = int(s[PPU_MODE])
        clk = int(s[PPU_CLOCK])
        need = mode_length(mode)
        if clk < need:
            break
        s[PPU_CLOCK] = clk - need
        changed = True
        if mode == 2:
            s[PPU_MODE] = 3
        elif mode == 3:
            s[PPU_MODE] = 0
            render_line(m, s, fb)
        elif mode == 0:
            ly = i64(m[0xFF44]) + 1
            m[0xFF44] = ly
            if ly == 144:
                s[PPU_MODE] = 1
                m[0xFF0F] = i64(m[0xFF0F]) | 0x01  # VBlank interrupt
                s[FRAME_READY] = 1
                s[FRAMES] += 1
            else:
                s[PPU_MODE] = 2
        else:
            ly = i64(m[0xFF44]) + 1
            if ly > 153:
                ly = 0
                s[PPU_MODE] = 2
                s[WIN_LINE] = 0
            m[0xFF44] = ly
    s[PPU_NEXT] = mode_length(int(s[PPU_MODE]))
    if changed:
        update_stat(m, s)


@jit_inline
def ppu_step(m, s, fb, cycles):
    """Fast path, executed after every instruction: one add and one compare.
    ``PPU_NEXT`` is the sentinel ``NEVER`` while the LCD is off."""
    clk = s[PPU_CLOCK] + cycles
    s[PPU_CLOCK] = clk
    if clk >= s[PPU_NEXT]:
        ppu_advance(m, s, fb)
