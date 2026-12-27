"""First-run compilation with progress.

numba compiles the emulator core the first time it runs (typically 30-60 s) and
caches the machine code. That wait looks like a hang, and a window that does
not process events for several seconds is flagged "not responding" by the
operating system.

The fix is to compile in a *child process*: the parent only watches it, so it
stays free to animate a spinner and answer window events, and there is no GIL
contention with the compiler. When the child finishes the cache is warm and the
parent loads it in a fraction of a second.

``main`` is the child's entry point (it is started with ``python -c`` rather than
``-m`` because the package imports this module).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from typing import TextIO

from ._cache import is_warm

CHILD_COMMAND: list[str] = [
    sys.executable,
    "-c",
    "from gbjit.precompile import main; raise SystemExit(main())",
]
EXPECTED_TEXT = "usually under a minute"
POLL_INTERVAL = 0.08

Tick = Callable[[float], bool | None]


class CompileAborted(Exception):
    """The progress callback asked to stop (for example, the window was closed)."""


def ensure_compiled(on_tick: Tick | None = None, *, interval: float = POLL_INTERVAL) -> float:
    """Make sure the compiled-code cache is warm; returns seconds spent compiling.

    Does nothing (and returns 0) when the cache is already warm or JIT is off.
    ``on_tick(elapsed_seconds)`` is called about a dozen times a second while the
    child works; return ``True`` from it to abort.
    """
    if is_warm():
        return 0.0
    start = time.perf_counter()
    with tempfile.TemporaryFile() as err:
        try:
            child = subprocess.Popen(CHILD_COMMAND, stdout=subprocess.DEVNULL, stderr=err)
        except OSError:
            from . import warmup  # cannot spawn (frozen app, sandbox): compile in place

            if on_tick:
                on_tick(0.0)
            warmup()
            return time.perf_counter() - start
        try:
            while child.poll() is None:
                if on_tick and on_tick(time.perf_counter() - start):
                    raise CompileAborted
                time.sleep(interval)
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
            raise
        if child.returncode != 0:
            err.seek(0)
            detail = err.read().decode(errors="replace").strip()
            raise RuntimeError(f"compiling the emulator core failed:\n{detail}")
    return time.perf_counter() - start


class ConsoleSpinner:
    """A one-line terminal spinner. Falls back to a single message when the
    output is not a terminal (logs, CI, pipes)."""

    FRAMES = "|/-\\"  # plain ASCII so it renders in every Windows console

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = stream or sys.stderr
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.message = f"Compiling the emulator core (first run only, {EXPECTED_TEXT})"
        self._announced = False
        self._width = 0

    def __call__(self, elapsed: float) -> None:
        if self.tty:
            frame = self.FRAMES[int(elapsed * 10) % len(self.FRAMES)]
            line = f"{frame} {self.message} {int(elapsed)} s"
            self._width = max(self._width, len(line))
            self.stream.write("\r" + line)
            self.stream.flush()
        elif not self._announced:
            self.stream.write(self.message + "...\n")
            self.stream.flush()
        self._announced = True

    def finish(self, elapsed: float) -> None:
        if self.tty and self._announced:
            self.stream.write("\r" + " " * self._width + "\r")
        if self._announced:
            self.stream.write(f"Compiled in {elapsed:.0f} s; later runs start instantly.\n")
            self.stream.flush()


def compile_with_console_progress(stream: TextIO | None = None) -> float:
    """``ensure_compiled`` with a terminal spinner. Quiet when already warm."""
    if is_warm():
        return 0.0
    spinner = ConsoleSpinner(stream)
    elapsed = 0.0
    try:
        elapsed = ensure_compiled(spinner)
    except KeyboardInterrupt:
        if spinner.tty:
            spinner.stream.write("\n")
        raise SystemExit(130) from None
    spinner.finish(elapsed)
    return elapsed


def main() -> int:
    from . import warmup

    print(f"{warmup():.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
