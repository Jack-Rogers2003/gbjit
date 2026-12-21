"""Layout of the flat arrays that make up the whole machine state.

The emulator keeps *all* mutable state in three numpy arrays so the compiled
core never touches a Python object:

``mem``  (uint8)  the 64 KiB address space plus a few scratch regions
``ram``  (uint8)  cartridge RAM (battery-backed saves)
``s``    (int64)  registers, counters and every other scalar

The constants below are plain module-level ints; numba bakes them into the
machine code as literals, so ``s[PC]`` costs the same as a fixed-offset load.
"""

from __future__ import annotations

# --- registers: indices 0..7 follow the opcode "r" encoding (B C D E H L - A) --
R_B, R_C, R_D, R_E, R_H, R_L, R_F, R_A = range(8)
SP = 8
PC = 9

# --- CPU control ------------------------------------------------------------
IME = 10  # interrupt master enable
IME_PENDING = 11  # EI takes effect one instruction late
HALTED = 12
HALT_BUG = 13
CYCLES = 14  # total T-cycles executed (int64, never wraps in practice)

# --- timer ------------------------------------------------------------------
DIV_COUNTER = 15  # 16-bit internal counter; DIV is its upper byte

# --- PPU --------------------------------------------------------------------
PPU_CLOCK = 16
PPU_MODE = 17
WIN_LINE = 18
FRAME_READY = 19
STAT_LINE = 20
FRAMES = 21
PPU_NEXT = 34  # clock value at which the PPU next needs attention

# --- cartridge / MBC --------------------------------------------------------
MBC_KIND = 22  # 0 none, 1 MBC1, 3 MBC3, 5 MBC5
ROM_BANKS = 23
RAM_SIZE = 24
RAM_ENABLE = 25
MBC_B1 = 26
MBC_B2 = 27
MBC_MODE = 28
ROM0_OFF = 29  # byte offsets into ``rom``; recomputed on every bank write
ROM1_OFF = 30
RAM_OFF = 31  # -1 means "RAM not accessible"

# --- misc -------------------------------------------------------------------
JOY = 32  # bit set = pressed: R L U D A B Select Start
SERIAL_LEN = 33

# --- MBC3 real-time clock ---------------------------------------------------
RTC_PRESENT = 35
RTC_LAST = 36  # value of CYCLES at the last sync
RTC_ACC = 37  # cycles accumulated towards the next second
RTC_S = 38
RTC_M = 39
RTC_H = 40
RTC_D = 41  # 9-bit day counter
RTC_FLAGS = 42  # bit 6 = halt, bit 7 = day-counter carry
RTC_LATCH_PREV = 43  # last value written to the latch register
RTC_SEL = 44  # selected RTC register 0..4, or -1
RTC_LS = 45  # latched copies: seconds, minutes, hours, day low, day high/flags
RTC_LM = 46
RTC_LH = 47
RTC_LD = 48
RTC_LDH = 49

STATE_SIZE = 56
CYCLES_PER_SECOND = 4194304

# --- flag bits ----------------------------------------------------------------
FLAG_Z = 0x80
FLAG_N = 0x40
FLAG_H = 0x20
FLAG_C = 0x10

# --- memory block layout ------------------------------------------------------
ADDRESS_SPACE = 0x10000
SERIAL_BASE = 0x10000  # captured serial-port bytes (test ROMs print here)
SERIAL_CAP = 0x1000
LINE_BG = 0x11000  # per-scanline BG colour indices (sprite priority)
CLAIM = 0x11100  # per-scanline "pixel already claimed by a sprite"
SPR_LIST = 0x11200  # up to 10 OAM indices selected for the current line
MEM_SIZE = 0x11300

# --- screen -------------------------------------------------------------------
SCREEN_W = 160
SCREEN_H = 144
CYCLES_PER_FRAME = 70224

# --- joypad bits ----------------------------------------------------------------
BUTTONS = {
    "right": 0x01,
    "left": 0x02,
    "up": 0x04,
    "down": 0x08,
    "a": 0x10,
    "b": 0x20,
    "select": 0x40,
    "start": 0x80,
}
