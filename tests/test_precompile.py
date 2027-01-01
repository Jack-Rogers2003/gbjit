"""First-run compile: warm-cache detection, the child-process compile and the progress UI."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

import pytest

import gbjit
from gbjit import _cache, cli, precompile
from gbjit.precompile import CompileAborted, ConsoleSpinner, ensure_compiled

if TYPE_CHECKING:
    import pygame


@pytest.fixture
def cold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty cache directory, so the cache counts as cold."""
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("NUMBA_DISABLE_JIT", raising=False)
    return tmp_path / "cache"


def stub_child(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    monkeypatch.setattr(precompile, "CHILD_COMMAND", [sys.executable, "-c", code])


# ------------------------------------------------------------------ cache state
def test_fingerprint_changes_when_any_source_changes(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1")
    (tmp_path / "b.py").write_text("y = 2")
    before = _cache.fingerprint(tmp_path)
    assert _cache.fingerprint(tmp_path) == before
    (tmp_path / "b.py").write_text("y = 3")
    assert _cache.fingerprint(tmp_path) != before


def test_cache_is_cold_until_marked_warm(cold: Path) -> None:
    assert not _cache.is_warm()
    _cache.mark_warm()
    assert _cache.is_warm()


def test_a_source_change_makes_the_cache_cold_again(
    cold: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cache.mark_warm()
    monkeypatch.setattr(_cache, "fingerprint", lambda package_dir=None: "0123456789abcdef")
    assert not _cache.is_warm()


def test_nothing_to_compile_when_jit_is_disabled(
    cold: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NUMBA_DISABLE_JIT", "1")
    assert _cache.is_warm()
    _cache.mark_warm()
    assert not cold.exists()


# ------------------------------------------------------------------ child process
def test_ensure_compiled_watches_the_child_and_reports_progress(
    cold: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_child(monkeypatch, "import time; time.sleep(0.5)")
    ticks: list[float] = []
    elapsed = ensure_compiled(ticks.append, interval=0.05)
    assert elapsed >= 0.45
    assert len(ticks) >= 5  # the caller got control back many times while it waited
    assert ticks == sorted(ticks)


def test_ensure_compiled_does_nothing_when_warm(
    cold: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cache.mark_warm()
    stub_child(monkeypatch, "raise SystemExit(7)")  # would raise if it were started
    calls = []
    assert ensure_compiled(calls.append) == 0.0
    assert calls == []


def test_a_failing_child_is_reported_with_its_error(
    cold: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_child(monkeypatch, "import sys; sys.stderr.write('boom: no llvm'); sys.exit(1)")
    with pytest.raises(RuntimeError, match="boom: no llvm"):
        ensure_compiled(interval=0.01)


def test_closing_the_window_aborts_and_stops_the_child(
    cold: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_child(monkeypatch, "import time; time.sleep(60)")
    started = time.perf_counter()
    with pytest.raises(CompileAborted):
        ensure_compiled(lambda elapsed: elapsed > 0.2, interval=0.02)
    assert time.perf_counter() - started < 10  # did not wait out the child


def test_falls_back_to_compiling_in_place_when_a_child_cannot_start(
    cold: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(precompile, "CHILD_COMMAND", ["/no/such/python"])
    compiled = []
    monkeypatch.setattr(gbjit, "warmup", lambda: compiled.append(True) or 0.0)
    ticks = []
    ensure_compiled(ticks.append)
    assert compiled == [True] and ticks == [0.0]


# ------------------------------------------------------------------ console spinner
class FakeTerminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_spinner_prints_one_plain_line_when_output_is_not_a_terminal() -> None:
    out = io.StringIO()
    spinner = ConsoleSpinner(out)
    for elapsed in (0.0, 0.1, 0.2, 5.0):
        spinner(elapsed)
    spinner.finish(5.0)
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("Compiling the emulator core")
    assert lines[1].startswith("Compiled in 5 s")
    assert len(lines) == 2 and "\r" not in out.getvalue()


def test_spinner_animates_in_place_on_a_terminal_and_cleans_up() -> None:
    out = FakeTerminal()
    spinner = ConsoleSpinner(out)
    for elapsed in (0.0, 0.1, 0.2, 0.3):
        spinner(elapsed)
    spinner.finish(0.3)
    text = out.getvalue()
    assert text.count("\r") >= 5
    frames = {line.strip()[:1] for line in text.split("\r") if "Compiling" in line}
    assert len(frames) >= 3  # the glyph actually changes between updates
    assert text.rstrip().endswith("later runs start instantly.")


def test_spinner_is_silent_when_nothing_was_compiled() -> None:
    out = io.StringIO()
    ConsoleSpinner(out).finish(0.0)
    assert out.getvalue() == ""


def test_console_progress_is_quiet_when_the_cache_is_warm(
    cold: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cache.mark_warm()
    assert precompile.compile_with_console_progress() == 0.0
    assert capsys.readouterr().err == ""


# ------------------------------------------------------------------ launchers
@pytest.fixture
def rom_file(tmp_path: Path) -> Path:
    path = tmp_path / "spin.gb"
    path.write_bytes(gbjit.build_rom(b"\x18\xfe"))
    return path


def test_commands_that_run_the_core_show_progress_first(
    monkeypatch: pytest.MonkeyPatch, rom_file: Path, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli, "compile_with_console_progress", lambda: calls.append("compile"))
    cli.main(["test", str(rom_file), "--max-frames", "2"])
    cli.main(["record", str(rom_file), "-o", str(tmp_path / "o.wav"), "--frames", "2"])
    assert calls == ["compile", "compile"]


def test_serve_compiles_before_accepting_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    order: list[str] = []
    monkeypatch.setattr(cli, "compile_with_console_progress", lambda: order.append("compile"))
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: order.append("serve"))
    cli.main(["serve", "--data-dir", str(tmp_path)])
    assert order == ["compile", "serve"]


def test_info_does_not_wait_for_a_compile(monkeypatch: pytest.MonkeyPatch, rom_file: Path) -> None:
    def boom() -> None:
        raise AssertionError("info should not compile")

    monkeypatch.setattr(cli, "compile_with_console_progress", boom)
    assert cli.main(["info", str(rom_file)]) == 0


# ------------------------------------------------------------------ window spinner
@pytest.fixture
def window(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[ModuleType, pygame.Surface], None, None]:
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    surface = pygame.display.set_mode((320, 288))
    yield pygame, surface
    pygame.quit()


def test_window_spinner_draws_animated_frames(window: tuple[ModuleType, pygame.Surface]) -> None:
    from gbjit.display import BACKGROUND, _compile_screen, _PygameCompileAPI

    pygame, surface = window
    draw = _compile_screen(cast(_PygameCompileAPI, pygame), surface)
    assert draw(0.0) is False
    first = pygame.image.tobytes(surface, "RGB")
    assert draw(0.5) is False
    assert pygame.image.tobytes(surface, "RGB") != first  # the spinner moved
    assert tuple(surface.get_at((2, 2)))[:3] == BACKGROUND


def test_window_spinner_asks_to_stop_when_the_window_is_closed(
    window: tuple[ModuleType, pygame.Surface],
) -> None:
    from gbjit.display import _compile_screen, _PygameCompileAPI

    pygame, surface = window
    draw = _compile_screen(cast(_PygameCompileAPI, pygame), surface)
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    assert draw(1.0) is True


def test_window_spinner_has_a_loading_state(window: tuple[ModuleType, pygame.Surface]) -> None:
    from gbjit.display import _compile_screen, _PygameCompileAPI

    pygame, surface = window
    draw = _compile_screen(cast(_PygameCompileAPI, pygame), surface)
    draw(0.0)
    compiling = pygame.image.tobytes(surface, "RGB")
    draw(0.0, loading=True)
    assert pygame.image.tobytes(surface, "RGB") != compiling


# ------------------------------------------------------------------ the real thing
@pytest.mark.slow
def test_precompile_child_really_warms_the_cache(tmp_path: Path) -> None:
    env = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path / "cache")}
    env.pop("NUMBA_DISABLE_JIT", None)
    done = subprocess.run(
        precompile.CHILD_COMMAND, env=env, capture_output=True, text=True, timeout=280
    )
    assert done.returncode == 0, done.stderr
    marker = list((tmp_path / "cache").glob("warm-*.ok"))
    assert len(marker) == 1
    assert any((tmp_path / "cache").rglob("*.nbi"))  # compiled kernels were written
