"""Interactive pygame front-end. Everything here is outside the hot loop:
it calls ``run_frame`` once per frame and converts the 160x144 shade buffer to
RGB with a four-entry lookup table."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .cartridge import Cartridge
from .emulator import GameBoy
from .precompile import EXPECTED_TEXT, CompileAborted, ensure_compiled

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


BACKGROUND = (224, 248, 208)
INK = (8, 24, 32)


def _compile_screen(pygame, window):  # type: ignore[no-untyped-def]
    """Returns a callback that draws one frame of the compile-wait screen.

    It pumps window events every call, which is what keeps the operating system
    from deciding the application has stopped responding. Returning ``True``
    asks the caller to stop (the window was closed).
    """
    import math

    width, height = window.get_size()
    big = pygame.font.Font(None, max(24, width // 18))
    small = pygame.font.Font(None, max(18, width // 26))
    dots = 12
    radius = min(width, height) // 9

    def draw(elapsed: float, loading: bool = False) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
        window.fill(BACKGROUND)
        head = int(elapsed * 10) % dots
        cx, cy = width // 2, height // 2 - radius // 2
        for i in range(dots):
            fade = 1 - ((head - i) % dots) / dots  # the head is dark, the tail fades out
            angle = 2 * math.pi * i / dots - math.pi / 2
            colour = tuple(int(b + (k - b) * fade) for b, k in zip(BACKGROUND, INK, strict=True))
            size = max(2, int(radius / 4 * (0.5 + 0.5 * fade)))
            centre = (cx + int(radius * math.cos(angle)), cy + int(radius * math.sin(angle)))
            pygame.draw.circle(window, colour, centre, size)
        if loading:
            lines = ["Loading..."]
        else:
            lines = [
                "Compiling the emulator core",
                f"First run only, {EXPECTED_TEXT} ({int(elapsed)} s so far)",
            ]
        y = cy + radius + radius // 2
        for index, text in enumerate(lines):
            surface = (big if index == 0 else small).render(text, True, INK)
            window.blit(surface, surface.get_rect(center=(width // 2, y)))
            y += surface.get_height() + 6
        pygame.display.flip()
        return False

    return draw


def play(rom_path: Path, scale: int = 4, turbo: bool = False) -> None:
    try:
        import pygame
    except ImportError:
        raise SystemExit("pygame is not installed. Run: pip install 'gbjit[play]'") from None

    rom_bytes = rom_path.read_bytes()
    cartridge = Cartridge.parse(rom_bytes)  # fail on a bad ROM before opening a window
    save_path = rom_path.with_suffix(".sav")
    state_path = rom_path.with_suffix(".state")

    pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512, allowedchanges=0)
    pygame.init()
    audio = pygame.mixer.get_init() is not None
    channel = pygame.mixer.Channel(0) if audio else None
    size = (160 * scale, 144 * scale)
    window = pygame.display.set_mode(size)
    pygame.display.set_caption(f"gbjit - {cartridge.title}")

    # First run: compile in a child process while this window animates a spinner
    # and keeps answering the operating system's events.
    try:
        ensure_compiled(_compile_screen(pygame, window))
    except CompileAborted:
        pygame.quit()
        return
    _compile_screen(pygame, window)(0.0, loading=True)

    gb = GameBoy(rom_bytes)
    if gb.cartridge.has_battery and save_path.exists():
        gb.load_ram(save_path.read_bytes())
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
