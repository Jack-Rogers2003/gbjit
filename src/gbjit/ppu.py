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
    FB_BASE,
    FRAME_READY,
    FRAMES,
    LINE_BG,
    PPU_CLOCK,
    PPU_M3LEN,
    PPU_MODE,
    PPU_NEXT,
    PPU_NSPR,
    PPU_PHASE,
    PPU_VBLANK_M2,
    SPR_LIST,
    STAT_LINE,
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
P_DRAW = 1  # mode 3, 172+ dots
P_HBLANK = 2  # mode 0, until four dots before the end of the line
P_HBLANK_B = 3  # mode 0, last four dots: LY already shows the next line
P_VBLANK = 4  # mode 1
P_VBLANK_B = 5
P_PRELUDE = 6  # first line after LCD on: mode 0 where mode 2 would be


@jit
def phase_length(s):
    phase = int(s[PPU_PHASE])
    if phase in (P_OAM, P_PRELUDE):
        return 80
    if phase == P_DRAW:
        return int(s[PPU_M3LEN])
    if phase == P_HBLANK:
        return LY_CHANGE_DOT - 80 - int(s[PPU_M3LEN])
    if phase == P_VBLANK:
        return LY_CHANGE_DOT
    return 456 - LY_CHANGE_DOT  # HBLANK_B, VBLANK_B


@jit
def ppu_set_next(s):
    s[PPU_NEXT] = phase_length(s)


@jit
def update_stat(m, s):
    """Refresh STAT mode/coincidence bits and raise the STAT interrupt on a
    rising edge of the combined interrupt line ("STAT blocking")."""
    ly = i64(m[0xFF44])
    stat = i64(m[0xFF41])
    mode = int(s[PPU_MODE])
    phase = int(s[PPU_PHASE])
    # The LY=LYC comparison restarts four dots after LY changes.
    comparing = phase != P_HBLANK_B and phase != P_VBLANK_B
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
def lcd_off(m, s):
    m[0xFF44] = 0
    s[PPU_CLOCK] = 0
    s[PPU_MODE] = 0
    s[WIN_LINE] = 0
    # The LY=LYC flag and the STAT interrupt line keep their state while the
    # PPU is off: the comparison clock is not running.
    m[0xFF41] = (i64(m[0xFF41]) & 0x7C) | 0x80
    s[PPU_NEXT] = NEVER


@jit
def lcd_on(m, s):
    m[0xFF44] = 0
    s[PPU_CLOCK] = 0
    s[PPU_PHASE] = P_PRELUDE  # line 0 skips OAM scan and starts in mode 0
    s[PPU_MODE] = 0
    s[WIN_LINE] = 0
    ppu_set_next(s)
    update_stat(m, s)


@jit
def _draw_tile_row(m, s, base, row_addr, fine_y, start_px, x0, unsigned, bgp):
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
            m[base + x] = (bgp >> (c * 2)) & 3
            x += 1
            px += 1
            bit += 1


@jit
def _sprite_key(m, idx):
    return i64(m[0xFE00 + idx * 4 + 1]) * 64 + idx


@jit
def render_line(m, s):
    ly = i64(m[0xFF44])
    lcdc = i64(m[0xFF40])
    base = FB_BASE + ly * 160
    bgp = i64(m[0xFF47])
    unsigned = (lcdc & 0x10) != 0

    # ---- background -------------------------------------------------------
    if lcdc & 0x01:
        scx = i64(m[0xFF43])
        y = (ly + i64(m[0xFF42])) & 0xFF
        map_base = 0x9C00 if (lcdc & 0x08) else 0x9800
        row_addr = map_base + (y >> 3) * 32
        _draw_tile_row(m, s, base, row_addr, y & 7, scx, 0, unsigned, bgp)
    else:
        for x in range(160):
            m[LINE_BG + x] = 0
            m[base + x] = 0

    # ---- window -----------------------------------------------------------
    if (lcdc & 0x21) == 0x21 and ly >= i64(m[0xFF4A]):
        wx = i64(m[0xFF4B]) - 7
        if wx < 160:
            map_base = 0x9C00 if (lcdc & 0x40) else 0x9800
            wl = int(s[WIN_LINE])
            row_addr = map_base + (wl >> 3) * 32
            x0 = wx if wx > 0 else 0
            _draw_tile_row(m, s, base, row_addr, wl & 7, x0 - wx, x0, unsigned, bgp)
            s[WIN_LINE] = wl + 1

    # ---- sprites ----------------------------------------------------------
    if lcdc & 0x02:
        height = 16 if (lcdc & 0x04) else 8
        n = int(s[PPU_NSPR])  # selected and sorted when the drawing phase began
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
                    m[base + px] = (pal >> (c * 2)) & 3


@jit
def _scan_sprites(m, s, ly, height):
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
def _sprite_penalty(m, n, scx):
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
def _enter_draw(m, s):
    """Mode 3 starts. Its length grows with the scroll position and with the
    sprites on the line."""
    s[PPU_PHASE] = P_DRAW
    s[PPU_MODE] = 3
    scx = i64(m[0xFF43])
    length = M3_BASE + (scx & 7)
    lcdc = i64(m[0xFF40])
    n = 0
    if lcdc & 0x02:
        n = _scan_sprites(m, s, i64(m[0xFF44]), 16 if (lcdc & 0x04) else 8)
        length += _sprite_penalty(m, n, scx)
    s[PPU_NSPR] = n
    s[PPU_M3LEN] = length


@jit
def ppu_advance(m, s):
    """Slow path: cross one or more phase boundaries."""
    changed = False
    s[PPU_VBLANK_M2] = 0
    while True:
        phase = int(s[PPU_PHASE])
        clk = int(s[PPU_CLOCK])
        need = phase_length(s)
        if clk < need:
            break
        s[PPU_CLOCK] = clk - need
        changed = True
        if phase in (P_OAM, P_PRELUDE):
            _enter_draw(m, s)
        elif phase == P_DRAW:
            render_line(m, s)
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
            if ly > 153:
                ly = 0
                s[WIN_LINE] = 0
            m[0xFF44] = ly
            s[PPU_PHASE] = P_VBLANK_B
        else:  # P_VBLANK_B
            if i64(m[0xFF44]) == 0:
                s[PPU_PHASE] = P_OAM
                s[PPU_MODE] = 2
            else:
                s[PPU_PHASE] = P_VBLANK
    ppu_set_next(s)
    if changed:
        update_stat(m, s)


@jit_inline
def ppu_step(m, s, cycles):
    """Fast path, executed after every instruction: one add and one compare.
    ``PPU_NEXT`` is the sentinel ``NEVER`` while the LCD is off."""
    clk = s[PPU_CLOCK] + cycles
    s[PPU_CLOCK] = clk
    if clk >= s[PPU_NEXT]:
        ppu_advance(m, s)


@jit
def vram_read_blocked(m, s):
    """VRAM reads are locked while the PPU draws; the lock starts four dots
    before STAT reports mode 3."""
    if (i64(m[0xFF40]) & 0x80) == 0:
        return False
    phase = int(s[PPU_PHASE])
    return phase == P_DRAW or (phase == P_OAM and s[PPU_CLOCK] >= 76)


@jit
def vram_write_blocked(m, s):
    """VRAM writes are only locked during the drawing phase proper."""
    return (i64(m[0xFF40]) & 0x80) != 0 and int(s[PPU_PHASE]) == P_DRAW


@jit
def oam_read_blocked(m, s):
    """OAM reads are locked from the first dot of a visible line until drawing
    ends."""
    if (i64(m[0xFF40]) & 0x80) == 0:
        return False
    phase = int(s[PPU_PHASE])
    if phase in (P_OAM, P_DRAW):
        return True
    return phase in (P_HBLANK_B, P_VBLANK_B) and i64(m[0xFF44]) < 144


@jit
def oam_write_blocked(m, s):
    """OAM writes are locked a little differently: they pass during the last
    four dots of line setup and in the four-dot gap between OAM scan and drawing."""
    if (i64(m[0xFF40]) & 0x80) == 0:
        return False
    phase = int(s[PPU_PHASE])
    if phase == P_DRAW:
        return True
    return phase == P_OAM and s[PPU_CLOCK] < 76
