"""Python-facing wrapper around the compiled core."""

from __future__ import annotations

import hashlib
import io
import struct
import time
from typing import Final

import numpy as np
from numpy.typing import NDArray

from . import core
from ._views import handle
from .apu import apu_sync
from .cartridge import Cartridge, CartridgeError
from .cpu import cpu_step
from .mmu import mbc_update, rb, wb
from .ppu import P_VBLANK_B, ppu_set_next, update_stat
from .rtc import rtc_add_seconds, rtc_sync
from .state import (
    APU_POWER,
    APU_WRITE,
    AUDIO_BASE,
    AUDIO_CAP,
    BGP_PAL_BASE,
    BUTTONS,
    CGB,
    CH1,
    CYCLES,
    DIV_COUNTER,
    FB_BASE,
    FB_RGB_BASE,
    FB_RGB_SIZE,
    FB_SIZE,
    FRAMES,
    IME,
    JOY,
    MBC_B1,
    MBC_KIND,
    MEM_SIZE,
    OBP_PAL_BASE,
    PC,
    PPU_MODE,
    PPU_PHASE,
    R_A,
    R_B,
    R_C,
    R_D,
    R_E,
    R_F,
    R_H,
    R_L,
    RAM_ENABLE,
    RAM_SIZE,
    ROM_BANKS,
    RTC_ACC,
    RTC_D,
    RTC_FLAGS,
    RTC_H,
    RTC_LAST,
    RTC_LATCH_PREV,
    RTC_LD,
    RTC_LDH,
    RTC_LH,
    RTC_LM,
    RTC_LS,
    RTC_M,
    RTC_PRESENT,
    RTC_S,
    SCREEN_H,
    SCREEN_W,
    SERIAL_BASE,
    SERIAL_IN,
    SERIAL_LEN,
    SERIAL_OUT_BYTE,
    SERIAL_OUT_READY,
    SP,
    SQ_ON,
    STATE_SIZE,
    SVBK,
    VBK,
)

# Classic green-tinted DMG palette, light to dark.
PALETTE: Final = np.array(
    [[0xE0, 0xF8, 0xD0], [0x88, 0xC0, 0x70], [0x34, 0x68, 0x56], [0x08, 0x18, 0x20]],
    dtype=np.uint8,
)

_STATE_VERSION = 5
_RTC_FOOTER_SIZE = 48  # de-facto standard (VBA/BGB) layout: 10 x u32 + u64 unix time

# Register values after the DMG boot ROM has finished.
_POST_BOOT_IO: Final = {
    0xFF00: 0xCF, 0xFF02: 0x7E, 0xFF07: 0xF8, 0xFF0F: 0xE1, 0xFF10: 0x80,
    0xFF11: 0xBF, 0xFF12: 0xF3, 0xFF14: 0xBF, 0xFF16: 0x3F, 0xFF19: 0xBF,
    0xFF1A: 0x7F, 0xFF1B: 0xFF, 0xFF1C: 0x9F, 0xFF1E: 0xBF, 0xFF20: 0xFF,
    0xFF23: 0xBF, 0xFF24: 0x77, 0xFF25: 0xF3, 0xFF26: 0xF1, 0xFF40: 0x91,
    0xFF47: 0xFC, 0xFF48: 0xFF, 0xFF49: 0xFF,
}  # fmt: skip

_REG_INDEX: Final = {
    "A": R_A, "F": R_F, "B": R_B, "C": R_C, "D": R_D, "E": R_E, "H": R_H,
    "L": R_L, "SP": SP, "PC": PC,
}  # fmt: skip


class StateError(ValueError):
    """Raised when a save state does not match the loaded ROM or is corrupt."""


class GameBoy:
    """A Game Boy (DMG) with a cartridge inserted and the boot ROM skipped."""

    def __init__(self, rom: bytes | bytearray | NDArray[np.uint8]) -> None:
        data = bytes(rom)
        self.cartridge = Cartridge.parse(data)
        cart = self.cartridge
        self._rom_sha = cart.sha256

        padded = np.zeros(cart.rom_banks * 0x4000, dtype=np.uint8)
        padded[: len(data)] = np.frombuffer(data, dtype=np.uint8)
        self.rom: NDArray[np.uint8] = padded
        self.ram: NDArray[np.uint8] = np.zeros(cart.ram_size, dtype=np.uint8)
        self.mem: NDArray[np.uint8] = np.zeros(MEM_SIZE, dtype=np.uint8)
        self.s: NDArray[np.int64] = np.zeros(STATE_SIZE, dtype=np.int64)
        # The framebuffer is a view into the main memory block (see ``state.FB_BASE``).
        self.fb: NDArray[np.uint8] = self.mem[FB_BASE : FB_BASE + FB_SIZE]
        self.fb_rgb: NDArray[np.uint8] = self.mem[FB_RGB_BASE : FB_RGB_BASE + FB_RGB_SIZE].reshape(
            SCREEN_H, SCREEN_W, 3
        )
        # Handles are created once: the arrays are never reallocated, only
        # modified in place, so the addresses stay valid for the object's life.
        self._h = (
            handle(self.mem),
            handle(self.rom),
            handle(self.ram),
            handle(self.s),
            self.rom.size,
            self.ram.size,
        )
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        cart = self.cartridge
        self.mem.fill(0)
        self.s.fill(0)
        self.fb.fill(0)
        for addr, value in _POST_BOOT_IO.items():
            self.mem[addr] = value
        s = self.s
        s[R_A], s[R_F], s[R_B], s[R_C] = 0x01, 0xB0, 0x00, 0x13
        s[R_D], s[R_E], s[R_H], s[R_L] = 0x00, 0xD8, 0x01, 0x4D
        s[SP] = 0xFFFE
        s[PC] = 0x0100
        s[MBC_KIND] = cart.mbc
        s[ROM_BANKS] = cart.rom_banks
        s[RAM_SIZE] = cart.ram_size
        s[MBC_B1] = 1
        s[RTC_PRESENT] = 1 if cart.has_rtc else 0
        s[RTC_LATCH_PREV] = 0xFF  # a lone 0x01 write must not latch
        s[RAM_ENABLE] = 1 if cart.mbc in (0, 8) else 0
        if cart.cgb_supported:
            # CGB-only and CGB-enhanced cartridges boot in CGB mode.
            s[CGB] = 1
            s[SVBK] = 1
            s[VBK] = 0
            s[R_A], s[R_F], s[R_B], s[R_C] = 0x11, 0x80, 0x00, 0x00
            s[R_D], s[R_E], s[R_H], s[R_L] = 0xFF, 0x56, 0x00, 0x0D
            self.mem[BGP_PAL_BASE : BGP_PAL_BASE + 64 : 2] = 0xFF
            self.mem[BGP_PAL_BASE + 1 : BGP_PAL_BASE + 64 : 2] = 0x7F
            self.mem[OBP_PAL_BASE : OBP_PAL_BASE + 64 : 2] = 0xFF
            self.mem[OBP_PAL_BASE + 1 : OBP_PAL_BASE + 64 : 2] = 0x7F
            self.fb_rgb.fill(0xFF)
        mbc_update(s)
        s[APU_POWER] = 1
        s[CH1 + SQ_ON] = 1
        self._audio_read = 0
        s[SERIAL_IN] = 0xFF
        s[DIV_COUNTER] = 0xABCC
        s[PPU_MODE] = 1
        self.mem[0xFF44] = 0
        s[PPU_PHASE] = P_VBLANK_B
        ppu_set_next(s)
        update_stat(self.mem, s)

    # -------------------------------------------------------------- execution
    def run_frame(self) -> None:
        """Emulate until the next VBlank."""
        core.run_frame(*self._h)

    def run_frames(self, n: int) -> None:
        """Emulate ``n`` frames in a single call into compiled code."""
        core.run_frames(*self._h, n)

    def step(self, n: int = 1) -> int:
        """Execute ``n`` instructions; returns elapsed T-cycles."""
        return int(core.run_instructions(*self._h, n))

    def cpu_only_step(self) -> int:
        """Execute one instruction without advancing timer/PPU."""
        return int(cpu_step(self.mem, self.rom, self.ram, self.s))

    # ------------------------------------------------------------ introspection
    @property
    def frames(self) -> int:
        return int(self.s[FRAMES])

    @property
    def cycles(self) -> int:
        return int(self.s[CYCLES])

    @property
    def pc(self) -> int:
        return int(self.s[PC])

    @property
    def ime(self) -> bool:
        return bool(self.s[IME])

    def reg(self, name: str) -> int:
        name = name.upper()
        if name in ("AF", "BC", "DE", "HL"):
            hi, lo = name[0], name[1]
            return (int(self.s[_REG_INDEX[hi]]) << 8) | int(self.s[_REG_INDEX[lo]])
        return int(self.s[_REG_INDEX[name]])

    def set_reg(self, name: str, value: int) -> None:
        name = name.upper()
        if name in ("AF", "BC", "DE", "HL"):
            self.s[_REG_INDEX[name[0]]] = (value >> 8) & 0xFF
            self.s[_REG_INDEX[name[1]]] = value & 0xFF
        else:
            self.s[_REG_INDEX[name]] = value

    def read(self, addr: int) -> int:
        return int(rb(self.mem, self.rom, self.ram, self.s, addr & 0xFFFF))

    def write(self, addr: int, value: int) -> None:
        wb(self.mem, self.rom, self.ram, self.s, addr & 0xFFFF, value & 0xFF)

    def serial_output(self) -> bytes:
        n = int(self.s[SERIAL_LEN])
        return bytes(self.mem[SERIAL_BASE : SERIAL_BASE + n])

    def pop_serial_out(self) -> int | None:
        """Return and clear the last byte sent by an internal-clock serial transfer."""
        if not self.s[SERIAL_OUT_READY]:
            return None
        self.s[SERIAL_OUT_READY] = 0
        return int(self.s[SERIAL_OUT_BYTE]) & 0xFF

    def receive_serial(self, byte: int) -> None:
        """Deliver an incoming link-cable byte.

        If an external-clock transfer is armed (SC bit 7 set, bit 0 clear),
        completes the transfer immediately and raises the serial interrupt.
        Otherwise stages ``byte`` for the next internal-clock transfer.
        """
        byte &= 0xFF
        if (int(self.mem[0xFF02]) & 0x81) == 0x80:
            self.mem[0xFF01] = byte
            self.mem[0xFF02] = int(self.mem[0xFF02]) & 0x7F
            self.mem[0xFF0F] = int(self.mem[0xFF0F]) | 0x08
        else:
            self.s[SERIAL_IN] = byte

    # ------------------------------------------------------------------ video
    def shades(self) -> NDArray[np.uint8]:
        """Framebuffer as a ``(144, 160)`` array of shade indices 0-3."""
        return self.fb.reshape(SCREEN_H, SCREEN_W)

    def rgb(self) -> NDArray[np.uint8]:
        """Framebuffer as ``(144, 160, 3)`` RGB."""
        if self.s[CGB]:
            return self.fb_rgb
        return PALETTE[self.shades()]

    def screen_hash(self) -> str:
        return hashlib.sha256(self.fb.tobytes()).hexdigest()

    # ------------------------------------------------------------------ audio
    def drain_audio(self) -> NDArray[np.int16]:
        """Return the stereo samples produced since the last call as an
        ``(n, 2)`` int16 array at 44.1 kHz. If the caller falls more than about
        90 ms behind, the oldest samples are dropped."""
        apu_sync(self.mem, self.s)
        written = int(self.s[APU_WRITE])
        available = written - self._audio_read
        if available > AUDIO_CAP:
            self._audio_read = written - AUDIO_CAP
            available = AUDIO_CAP
        if available <= 0:
            return np.zeros((0, 2), dtype=np.int16)
        ring = self.mem[AUDIO_BASE : AUDIO_BASE + AUDIO_CAP * 4].view("<i2").reshape(AUDIO_CAP, 2)
        index = (np.arange(available) + self._audio_read) % AUDIO_CAP
        self._audio_read = written
        return ring[index]

    # ------------------------------------------------------------------ input
    def set_buttons(self, pressed: int) -> None:
        """Set the full button bitmask (see :data:`gbjit.state.BUTTONS`)."""
        newly = pressed & ~int(self.s[JOY])
        self.s[JOY] = pressed
        if newly:
            self.mem[0xFF0F] |= 0x10  # joypad interrupt

    def press(self, *names: str) -> None:
        self.set_buttons(int(self.s[JOY]) | _mask(names))

    def release(self, *names: str) -> None:
        self.set_buttons(int(self.s[JOY]) & ~_mask(names))

    # ----------------------------------------------------------------- saving
    def save_ram(self, now: float | None = None) -> bytes:
        """Battery-backed cartridge RAM (what a ``.sav`` file contains).

        Cartridges with a real-time clock get the usual 48-byte footer: the
        current and latched clock registers plus a wall-clock timestamp, so the
        clock can catch up for the time the game was switched off.
        """
        data = self.ram.tobytes()
        if not self.cartridge.has_rtc:
            return data
        rtc_sync(self.s)
        s = self.s
        day = int(s[RTC_D])
        current = (
            int(s[RTC_S]),
            int(s[RTC_M]),
            int(s[RTC_H]),
            day & 0xFF,
            ((day >> 8) & 1) | (int(s[RTC_FLAGS]) & 0xC0),
        )
        latched = tuple(int(s[i]) for i in (RTC_LS, RTC_LM, RTC_LH, RTC_LD, RTC_LDH))
        stamp = int(time.time() if now is None else now)
        return data + struct.pack("<10IQ", *current, *latched, stamp)

    def load_ram(self, data: bytes, now: float | None = None) -> None:
        size = len(self.ram)
        has_footer = self.cartridge.has_rtc and len(data) == size + _RTC_FOOTER_SIZE
        if len(data) != size and not has_footer:
            raise StateError(f"save RAM is {len(data)} bytes, expected {size}")
        self.ram[:] = np.frombuffer(data[:size], dtype=np.uint8)
        if has_footer:
            *regs, stamp = struct.unpack("<10IQ", data[size:])
            s = self.s
            s[RTC_S], s[RTC_M], s[RTC_H] = regs[0] & 0x3F, regs[1] & 0x3F, regs[2] & 0x1F
            s[RTC_D] = regs[3] | ((regs[4] & 1) << 8)
            s[RTC_FLAGS] = regs[4] & 0xC0
            s[RTC_LS], s[RTC_LM], s[RTC_LH], s[RTC_LD], s[RTC_LDH] = regs[5:10]
            s[RTC_LAST] = s[CYCLES]
            s[RTC_ACC] = 0
            elapsed = int(time.time() if now is None else now) - stamp
            if elapsed > 0 and not int(s[RTC_FLAGS]) & 0x40:
                rtc_add_seconds(s, elapsed)

    def save_state(self) -> bytes:
        """Serialize the complete machine. The state is just three flat arrays,
        so this is a compressed memory dump rather than field-by-field code."""
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            version=np.int64(_STATE_VERSION),
            rom_sha=np.frombuffer(self._rom_sha.encode(), dtype=np.uint8),
            mem=self.mem,
            ram=self.ram,
            s=self.s,
        )
        return buf.getvalue()

    def load_state(self, blob: bytes) -> None:
        try:
            with np.load(io.BytesIO(blob), allow_pickle=False) as npz:
                version = int(npz["version"])
                sha = bytes(npz["rom_sha"]).decode()
                mem, ram, s = npz["mem"], npz["ram"], npz["s"]
        except Exception as exc:  # untrusted blob: any parse failure is a StateError
            raise StateError(f"unreadable save state: {exc}") from exc
        if version != _STATE_VERSION:
            raise StateError(f"unsupported save-state version {version}")
        if sha != self._rom_sha:
            raise StateError("save state belongs to a different ROM")
        if mem.shape != self.mem.shape or ram.shape != self.ram.shape or s.shape != self.s.shape:
            raise StateError("save state has unexpected array sizes")
        self.mem[:] = mem
        self.ram[:] = ram
        self.s[:] = s
        self._audio_read = int(self.s[APU_WRITE])


def _mask(names: tuple[str, ...]) -> int:
    mask = 0
    for name in names:
        try:
            mask |= BUTTONS[name.lower()]
        except KeyError:
            raise ValueError(f"unknown button {name!r}") from None
    return mask


__all__ = ["PALETTE", "CartridgeError", "GameBoy", "StateError"]
