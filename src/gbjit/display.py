"""Interactive pygame front-end. Everything here is outside the hot loop:
it calls ``run_frame`` once per frame and converts the 160x144 shade buffer to
RGB with a four-entry lookup table."""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypeGuard, cast

import numpy as np

from .cartridge import Cartridge
from .emulator import GameBoy
from .precompile import EXPECTED_TEXT, CompileAborted, ensure_compiled
from .state import BUTTONS as BUTTON_BITS

if TYPE_CHECKING:
    import pygame

FRAME_RATE = 4194304 / 70224  # ~59.7275 Hz
Button: TypeAlias = Literal["right", "left", "up", "down", "a", "b", "start", "select"]
ControlAction: TypeAlias = Button | Literal["rewind"]

KEYMAP: dict[str, ControlAction] = {
    "right": "right",
    "left": "left",
    "up": "up",
    "down": "down",
    "z": "b",
    "x": "a",
    "return": "start",
    "backspace": "select",
    "right shift": "select",
    "r": "rewind",
}
GAME_BUTTONS: frozenset[Button] = frozenset(
    {"right", "left", "up", "down", "a", "b", "start", "select"}
)
REWIND_STRIDE = 6
REWIND_SECONDS = 5


BACKGROUND: tuple[int, int, int] = (224, 248, 208)
INK: tuple[int, int, int] = (8, 24, 32)


class _Joystick(Protocol):
    def init(self) -> None: ...

    def get_init(self) -> bool: ...

    def get_numhats(self) -> int: ...

    def get_hat(self, index: int) -> tuple[int, int]: ...

    def get_numaxes(self) -> int: ...

    def get_axis(self, index: int) -> float: ...

    def get_numbuttons(self) -> int: ...

    def get_button(self, index: int) -> bool: ...


class _JoystickAPI(Protocol):
    def get_count(self) -> int: ...

    def Joystick(self, index: int) -> _Joystick: ...


class _EventAPI(Protocol):
    def get(self) -> Sequence[pygame.event.Event]: ...


class _Font(Protocol):
    def render(self, text: str, antialias: bool, color: tuple[int, int, int]) -> pygame.Surface: ...


class _FontAPI(Protocol):
    def Font(self, name: str | None, size: int) -> _Font: ...


class _DrawAPI(Protocol):
    def circle(
        self,
        surface: pygame.Surface,
        color: tuple[int, int, int],
        center: tuple[int, int],
        radius: int,
    ) -> object: ...


class _DisplayAPI(Protocol):
    def flip(self) -> None: ...


class _CompileScreen(Protocol):
    def __call__(self, elapsed: float, loading: bool = False) -> bool: ...


class _PygameCompileAPI(Protocol):
    QUIT: int
    event: _EventAPI
    font: _FontAPI
    draw: _DrawAPI
    display: _DisplayAPI


class _PygameJoystickAPI(Protocol):
    joystick: _JoystickAPI


def _is_control_action(value: object) -> TypeGuard[ControlAction]:
    return isinstance(value, str) and value in GAME_BUTTONS | {"rewind"}


def _keymap_from_config(path: Path | None) -> dict[str, ControlAction]:
    if path is None:
        return KEYMAP.copy()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read keybindings {path}: {exc}") from None
    if not isinstance(config, dict):
        raise SystemExit("keybindings must be a JSON object mapping actions to key names")
    result: dict[str, ControlAction] = {}
    for action_value, keys in config.items():
        if not _is_control_action(action_value):
            raise SystemExit(f"unknown keybinding action {action_value!r}")
        action = action_value
        if isinstance(keys, str):
            key_names = [keys]
        elif isinstance(keys, list) and all(isinstance(key, str) for key in keys):
            key_names = [key for key in keys if isinstance(key, str)]
        else:
            raise SystemExit(f"keybinding for {action!r} must be a key name or list of key names")
        for key in key_names:
            normalized = key.strip().lower()
            if not normalized:
                raise SystemExit(f"keybinding for {action!r} cannot be empty")
            if normalized in result:
                raise SystemExit(f"key {normalized!r} is assigned more than once")
            result[normalized] = action
    return result


class RewindBuffer:
    def __init__(self, seconds: int = REWIND_SECONDS) -> None:
        self._states: deque[tuple[int, bytes]] = deque(maxlen=max(2, seconds * 60 // REWIND_STRIDE))
        self._last_frame: int | None = None

    def capture(self, frame: int, state: bytes) -> None:
        if frame % REWIND_STRIDE == 0 and frame != self._last_frame:
            self._states.append((frame, state))
            self._last_frame = frame

    def reset(self, frame: int, state: bytes) -> None:
        self._states.clear()
        self._states.append((frame, state))
        self._last_frame = frame

    def step_back(self, gb: GameBoy) -> int | None:
        if len(self._states) < 2:
            return None
        self._states.pop()
        frame, state = self._states[-1]
        gb.load_state(state)
        return frame


def _controller_controls(joysticks: Sequence[_Joystick]) -> set[ControlAction]:
    controls: set[ControlAction] = set()
    for joystick in joysticks:
        if not joystick.get_init():
            continue
        if joystick.get_numhats():
            x, y = joystick.get_hat(0)
            if x < 0:
                controls.add("left")
            elif x > 0:
                controls.add("right")
            if y < 0:
                controls.add("down")
            elif y > 0:
                controls.add("up")
        if joystick.get_numaxes() >= 2:
            x, y = joystick.get_axis(0), joystick.get_axis(1)
            if x < -0.5:
                controls.add("left")
            elif x > 0.5:
                controls.add("right")
            if y < -0.5:
                controls.add("up")
            elif y > 0.5:
                controls.add("down")
        count = joystick.get_numbuttons()
        # Common SDL joystick layout: A, B, X, Y, shoulders, Back, Start.
        for index, name in ((0, "a"), (1, "b"), (6, "select"), (7, "start")):
            if count > index and joystick.get_button(index):
                controls.add(name)
        if count > 4 and joystick.get_button(4):
            controls.add("rewind")
    return controls


def _connected_joysticks(pygame: _PygameJoystickAPI, joysticks: list[_Joystick]) -> list[_Joystick]:
    count = pygame.joystick.get_count()
    if len(joysticks) != count or any(not item.get_init() for item in joysticks):
        joysticks = []
        for index in range(count):
            joystick = pygame.joystick.Joystick(index)
            joystick.init()
            joysticks.append(joystick)
    return joysticks


def _compile_screen(pygame: _PygameCompileAPI, window: pygame.Surface) -> _CompileScreen:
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
            colour = (
                int(BACKGROUND[0] + (INK[0] - BACKGROUND[0]) * fade),
                int(BACKGROUND[1] + (INK[1] - BACKGROUND[1]) * fade),
                int(BACKGROUND[2] + (INK[2] - BACKGROUND[2]) * fade),
            )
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


def play(
    rom_path: Path, scale: int = 4, turbo: bool = False, keybindings: Path | None = None
) -> None:
    try:
        import pygame
    except ImportError:
        raise SystemExit("pygame is not installed. Run: pip install 'gbjit[play]'") from None

    rom_bytes = rom_path.read_bytes()
    cartridge = Cartridge.parse(rom_bytes)  # fail on a bad ROM before opening a window
    keymap = _keymap_from_config(keybindings)
    save_path = rom_path.with_suffix(".sav")
    state_path = rom_path.with_suffix(".state")

    pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512, allowedchanges=0)
    pygame.init()
    pygame.joystick.init()
    pygame_joystick_api = cast(_PygameJoystickAPI, pygame)
    pygame_compile_api = cast(_PygameCompileAPI, pygame)
    joysticks = _connected_joysticks(pygame_joystick_api, [])
    audio = pygame.mixer.get_init() is not None
    channel = pygame.mixer.Channel(0) if audio else None
    size = (160 * scale, 144 * scale)
    window = pygame.display.set_mode(size)
    pygame.display.set_caption(f"gbjit - {cartridge.title}")

    # First run: compile in a child process while this window animates a spinner
    # and keeps answering the operating system's events.
    try:
        ensure_compiled(_compile_screen(pygame_compile_api, window))
    except CompileAborted:
        pygame.quit()
        return
    _compile_screen(pygame_compile_api, window)(0.0, loading=True)

    gb = GameBoy(rom_bytes)
    if gb.cartridge.has_battery and save_path.exists():
        gb.load_ram(save_path.read_bytes())
    surface = pygame.Surface((160, 144))
    clock = pygame.time.Clock()
    last_title = time.perf_counter()
    shown = 0
    running = True
    held_keys: set[str] = set()
    rewind = RewindBuffer()
    rewind.capture(0, gb.save_state())
    frame_number = 0
    next_rewind = 0.0
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type in (pygame.KEYDOWN, pygame.KEYUP):
                    name = pygame.key.name(event.key).lower()
                    down = event.type == pygame.KEYDOWN
                    if name in keymap:
                        if down:
                            held_keys.add(name)
                        else:
                            held_keys.discard(name)
                    elif down and name == "escape":
                        running = False
                    elif down and name == "tab":
                        turbo = not turbo
                    elif down and name == "f5":
                        state_path.write_bytes(gb.save_state())
                    elif down and name == "f9" and state_path.exists():
                        gb.load_state(state_path.read_bytes())
                        frame_number = gb.frames
                        rewind = RewindBuffer()
                        rewind.reset(frame_number, gb.save_state())

            joysticks = _connected_joysticks(pygame_joystick_api, joysticks)
            controls = {keymap[key] for key in held_keys}
            controls |= _controller_controls(joysticks)
            game_controls = controls & GAME_BUTTONS
            button_mask = sum(BUTTON_BITS[name] for name in game_controls)
            gb.set_buttons(button_mask)

            rewinding = "rewind" in controls
            now = time.perf_counter()
            if rewinding:
                if now >= next_rewind:
                    restored_frame = rewind.step_back(gb)
                    if restored_frame is not None:
                        frame_number = restored_frame
                        gb.set_buttons(button_mask)
                        if channel is not None:
                            channel.stop()
                    next_rewind = now + 0.1
            else:
                rewind.capture(frame_number, gb.save_state())
                gb.run_frame()
                frame_number += 1

            samples = gb.drain_audio()
            if not rewinding and channel is not None and not turbo and len(samples):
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
            if rewinding or (not turbo and channel is None):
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
