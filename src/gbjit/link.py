"""Virtual Game Boy link cable connecting two :class:`~gbjit.GameBoy` instances."""

from __future__ import annotations

from .emulator import GameBoy
from .state import CYCLES_PER_FRAME, SERIAL_IN


class LinkCable:
    """Connect two :class:`GameBoy` instances and exchange serial bytes in lockstep."""

    def __init__(self, a: GameBoy, b: GameBoy, *, slice_cycles: int = 512) -> None:
        if slice_cycles < 1:
            raise ValueError("slice_cycles must be >= 1")
        self.a = a
        self.b = b
        self.slice_cycles = slice_cycles

    def _exchange_pair(self, sender: GameBoy, peer: GameBoy) -> None:
        if (int(peer.mem[0xFF02]) & 0x81) == 0x80:
            sender.s[SERIAL_IN] = int(peer.mem[0xFF01])
        out = sender.pop_serial_out()
        if out is not None:
            peer.receive_serial(out)

    def step_cycles(self, cycles: int) -> None:
        """Advance both machines by approximately ``cycles`` T-cycles, exchanging serial bytes."""
        remaining = cycles
        while remaining > 0:
            chunk = min(self.slice_cycles, remaining)
            # Pre-seed incoming byte if peer is already armed on external clock.
            if (int(self.b.mem[0xFF02]) & 0x81) == 0x80:
                self.a.s[SERIAL_IN] = int(self.b.mem[0xFF01])
            if (int(self.a.mem[0xFF02]) & 0x81) == 0x80:
                self.b.s[SERIAL_IN] = int(self.a.mem[0xFF01])

            a_target = self.a.cycles + chunk
            b_target = self.b.cycles + chunk
            while self.a.cycles < a_target:
                self.a.step(1)
            while self.b.cycles < b_target:
                self.b.step(1)

            self._exchange_pair(self.a, self.b)
            self._exchange_pair(self.b, self.a)
            remaining -= chunk

    def run_frames(self, frames: int = 1) -> None:
        """Run both machines for ``frames`` frames while keeping the link cable synced."""
        if frames < 0:
            raise ValueError("frames must be >= 0")
        self.step_cycles(frames * CYCLES_PER_FRAME)
