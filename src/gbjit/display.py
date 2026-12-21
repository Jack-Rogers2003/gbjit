"""Interactive pygame front-end. Everything here is outside the hot loop:
it calls ``run_frame`` once per frame and converts the 160x144 shade buffer to
RGB with a four-entry lookup table."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .emulator import GameBoy

FRAME_RATE = 4194304 / 70224  # ~59.7275 Hz

KEYMAP = {
    "right": "right",
    "left": "left",
    "up": "up",
    "down": "down",
    "z": "b",
    "x": "a",
    "return": "start",
    "backspace": "select",
    "right shift": "select",
}


def play(rom_path: Path, scale: int = 4, turbo: bool = False) -> None:
    try:
        import pygame
    except ImportError:
        raise SystemExit("pygame is not installed. Run: pip install 'gbjit[play]'") from None

    gb = GameBoy(rom_path.read_bytes())
    save_path = rom_path.with_suffix(".sav")
    state_path = rom_path.with_suffix(".state")
    if gb.cartridge.has_battery and save_path.exists():
        gb.load_ram(save_path.read_bytes())

    pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512, allowedchanges=0)
    pygame.init()
    audio = pygame.mixer.get_init() is not None
    channel = pygame.mixer.Channel(0) if audio else None
    size = (160 * scale, 144 * scale)
    window = pygame.display.set_mode(size)
    pygame.display.set_caption(f"gbjit - {gb.cartridge.title}")
    surface = pygame.Surface((160, 144))
    clock = pygame.time.Clock()
    last_title = time.perf_counter()
    shown = 0
    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type in (pygame.KEYDOWN, pygame.KEYUP):
                    name = pygame.key.name(event.key)
                    down = event.type == pygame.KEYDOWN
                    if name in KEYMAP:
                        (gb.press if down else gb.release)(KEYMAP[name])
                    elif down and name == "escape":
                        running = False
                    elif down and name == "tab":
                        turbo = not turbo
                    elif down and name == "f5":
                        state_path.write_bytes(gb.save_state())
                    elif down and name == "f9" and state_path.exists():
                        gb.load_state(state_path.read_bytes())

            gb.run_frame()
            samples = gb.drain_audio()
            if channel is not None and not turbo and len(samples):
                # Audio-clocked pacing: wait until the previously queued chunk has
                # started playing, then queue this frame's samples.
                while channel.get_queue() is not None:
                    pygame.time.wait(1)
                sound = pygame.mixer.Sound(buffer=samples.tobytes())
                if channel.get_busy():
                    channel.queue(sound)
                else:
                    channel.play(sound)
            frame = np.ascontiguousarray(gb.rgb().swapaxes(0, 1))
            pygame.surfarray.blit_array(surface, frame)
            pygame.transform.scale(surface, size, window)
            pygame.display.flip()
            if not turbo and channel is None:
                clock.tick(FRAME_RATE)

            shown += 1
            now = time.perf_counter()
            if now - last_title >= 1.0:
                mode = " [turbo]" if turbo else ""
                pygame.display.set_caption(
                    f"gbjit - {gb.cartridge.title} - {shown / (now - last_title):.0f} fps{mode}"
                )
                last_title, shown = now, 0
    finally:
        if gb.cartridge.has_battery and gb.cartridge.ram_size:
            save_path.write_bytes(gb.save_ram())
        pygame.quit()
