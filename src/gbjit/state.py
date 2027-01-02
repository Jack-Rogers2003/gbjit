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
MBC_KIND = 22  # 0 none, 1 MBC1, 2 MBC2, 3 MBC3, 5 MBC5, 6 MBC6, 7 MBC7, 8 HuC1, 9 HuC3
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

# --- APU (audio) ------------------------------------------------------------
APU_POWER = 50
APU_PENDING = 51  # cycles not yet processed by the APU
APU_SEQ_CLK = 52  # cycles into the current 8192-cycle frame-sequencer step
APU_SEQ_STEP = 53  # the NEXT sequencer step to run (0-7)
APU_SAMPLE_ACC = 54  # fixed-point sample-rate accumulator
APU_WRITE = 55  # total stereo frames written to the ring buffer
APU_HP_L = 56  # DC-blocking filter state
APU_HP_R = 57

# Channel blocks. Squares share one layout so one set of functions serves both.
CH1 = 58  # 10 slots
CH2 = 68  # 10 slots
CH3 = 78  # 4 slots
CH4 = 82  # 6 slots
APU_ACC = 88  # 4 slots: level x cycles integrated over the current sample
APU_ACC_N = 92  # cycles integrated into the current sample

(
    SQ_ON,
    SQ_TIMER,
    SQ_POS,
    SQ_VOL,
    SQ_ENV,
    SQ_LEN,
    SQ_SHADOW,
    SQ_SWEEP_T,
    SQ_SWEEP_EN,
    SQ_NEG_USED,
) = range(10)
W_ON, W_TIMER, W_POS, W_LEN = range(4)
N_ON, N_TIMER, N_VOL, N_ENV, N_LEN, N_LFSR = range(6)

# --- per-instruction bus timing ----------------------------------------------
TIMA_DELAY = 95  # cycles until a pending TIMA reload/interrupt (0 = none)
ELAPSED = 93  # T-cycles consumed so far by the instruction being executed
SYNCED = 94  # how many of those the timer / PPU / APU have already been given

# --- Game Boy Color: double-speed mode ----------------------------------------
CGB = 96  # 1 when the cartridge is CGB-only and the machine identifies as a CGB
SPEED = 97  # 0 = normal speed, 1 = double speed (CPU and timer run 2x; PPU/APU do not)
SPEED_ARMED = 98  # KEY1 bit 0: a speed switch is armed and happens on STOP

PPU_PHASE = 100  # which stretch of the 456-dot line the PPU is in (see ppu.py)
PPU_NSPR = 102  # sprites selected for the current line (listed in SPR_LIST)
PPU_M3LEN = 101  # length of the drawing phase of the current line
PPU_VBLANK_M2 = 99  # set for the instant VBlank starts: STAT's mode-2 source also fires at line 144
PPU_PIXEL = 103  # next pixel (0..160) to emit in mode 3
PPU_DRAW_DOT = 104  # mode-3 dot at which PPU_PIXEL will be emitted
PPU_WIN_ACTIVE = 105  # 1 once the window has triggered on the current line
PPU_WIN_X = 106  # current X coordinate inside the window on this line
PPU_SPR_CURSOR = 107  # next sprite index in SPR_LIST for mode-3 stall accounting
PPU_SPR_LAST_TILE = 108  # last BG tile index that caused a sprite stall
PPU_SPR_PEN_REM = 109  # remaining sprite penalty dots budgeted for this line

# --- Game Boy Color: banking, palettes, HDMA --------------------------------
VBK = 110  # active VRAM bank (0 or 1)
SVBK = 111  # active WRAM bank at $D000-$DFFF (1..7)
BCPS = 112  # BG palette index + auto-increment (bit 7)
OCPS = 113  # OBJ palette index + auto-increment (bit 7)
HDMA_SRC = 114  # 16-bit HDMA source address
HDMA_DST = 115  # 16-bit HDMA destination address in VRAM ($8000-$9FF0)
HDMA_REM = 116  # remaining 16-byte blocks in active HBlank DMA
HDMA_ACTIVE = 117  # 1 when an HBlank DMA transfer is active
HDMA_PENDING = 118  # 1 when HBlank just started and 16 bytes of HDMA should copy

# --- OAM DMA ----------------------------------------------------------------
DMA_ACTIVE = 119  # 1 while an OAM DMA transfer is actively copying and blocking OAM
DMA_SRC = 120  # 16-bit source base address (high byte << 8)
DMA_BYTE = 121  # next byte index (0..159) to copy
DMA_PENDING = 122  # T-cycles until a newly written $FF46 transfer begins (8 -> 4 -> 0)
DMA_PENDING_SRC = 123  # source base address for the pending transfer
TIMA_RELOADED = 124  # 1 during the M-cycle immediately following a TIMA reload
SERIAL_BITS = 125  # remaining bits in an active internal-clock serial transfer
PPU_WIN_PEN_REM = 126  # remaining pre-budgeted window 6-dot penalty on this line
ROM2_OFF = 127  # MBC6 second ROM window ($6000-$7FFF)
RAM2_OFF = 128  # MBC6 second RAM window ($B000-$BFFF)
MBC6_ROMB = 129  # MBC6 second 8 KiB ROM bank index
MBC7_EE_STATE = 130  # MBC7 93LC56 EEPROM state
MBC7_EE_CMD = 131
MBC7_EE_BITS = 132
MBC7_EE_DATA = 133
MBC7_EE_WE = 134
MBC7_EE_PINS = 135
SERIAL_IN = 136  # incoming byte shifted into SB on the next internal-clock transfer
SERIAL_OUT_READY = 137  # 1 when an internal-clock transfer completed
SERIAL_OUT_BYTE = 138  # outgoing SB byte captured at transfer start

STATE_SIZE = 139
CYCLES_PER_SECOND = 4194304
CPU_HZ = CYCLES_PER_SECOND
AUDIO_RATE = 44100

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
AUDIO_BASE = 0x11300  # ring buffer of int16 stereo frames (little-endian)
AUDIO_CAP = 4096  # frames (about 93 ms)
FB_BASE = AUDIO_BASE + AUDIO_CAP * 4  # 160x144 shade indices, row-major
FB_SIZE = 160 * 144
VRAM1_BASE = FB_BASE + FB_SIZE  # 8 KiB CGB VRAM bank 1
VRAM1_SIZE = 0x2000
WRAM_EXTRA_BASE = VRAM1_BASE + VRAM1_SIZE  # 24 KiB CGB WRAM banks 2..7
WRAM_EXTRA_SIZE = 6 * 0x1000
BGP_PAL_BASE = WRAM_EXTRA_BASE + WRAM_EXTRA_SIZE  # 64 bytes: 8 CGB BG palettes x 4 x 2
OBP_PAL_BASE = BGP_PAL_BASE + 64  # 64 bytes: 8 CGB OBJ palettes x 4 x 2
FB_RGB_BASE = OBP_PAL_BASE + 64  # 160x144x3 RGB888 framebuffer for CGB
FB_RGB_SIZE = 160 * 144 * 3
MEM_SIZE = FB_RGB_BASE + FB_RGB_SIZE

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
