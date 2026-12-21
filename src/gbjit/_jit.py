"""Shared ``@njit`` configuration.

Every compiled function in the emulator core goes through :data:`jit` so the
compilation flags live in exactly one place:

* ``cache=True``      - compiled machine code is persisted to ``__pycache__``
  (or ``$NUMBA_CACHE_DIR``) so only the first run pays the compile cost.
* ``nogil=True``      - the GIL is released while emulating, which lets several
  emulator sessions run on separate threads in parallel.
* ``error_model="numpy"`` - skips Python's divide-by-zero / overflow checks.
* ``boundscheck`` is left off (numba default) for raw array speed.

Setting ``NUMBA_DISABLE_JIT=1`` runs the very same code as plain Python, which
is how the benchmark produces its pure-Python baseline.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _select_cache_dir() -> None:
    """Key numba's on-disk cache by a hash of this package's source.

    numba invalidates a cached function when *its own file* changes, but not
    when a function it calls in another file changes, so editing ``apu.py``
    could leave a stale ``core.py`` kernel in use. Giving every distinct source
    tree its own cache directory makes that impossible. An explicit
    ``NUMBA_CACHE_DIR`` (Docker, CI) is always respected.
    """
    if os.environ.get("NUMBA_CACHE_DIR") or os.environ.get("NUMBA_DISABLE_JIT") == "1":
        return
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    base = os.environ.get("GBJIT_CACHE_DIR") or str(Path.home() / ".cache" / "gbjit")
    root = Path(base) / "numba"
    target = root / digest.hexdigest()[:16]
    try:
        target.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(target)
        others = sorted(
            (d for d in root.iterdir() if d.is_dir() and d != target),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        for old in others[2:]:  # keep the two most recent other versions
            shutil.rmtree(old, ignore_errors=True)
    except OSError:
        pass  # unwritable home directory: fall back to numba's default location


_select_cache_dir()

import numpy as np  # noqa: E402
from numba import config, njit  # noqa: E402

_OPTIONS: dict[str, Any] = {"cache": True, "nogil": True, "error_model": "numpy"}


def jit(func: Callable[..., Any]) -> Any:
    """Compile ``func`` with the project-wide numba options."""
    return njit(**_OPTIONS)(func)


def jit_inline(func: Callable[..., Any]) -> Any:
    """Like :func:`jit`, but inlined into every caller at the numba IR level.

    Used for the tiny bus accessors: passing four array descriptors per call
    costs more than the work done inside them, and LLVM does not always
    inline them on its own.
    """
    return njit(inline="always", **_OPTIONS)(func)


# ``int(x)`` is a no-op on numba's uint8 values, and uint8/uint64 mixed with
# int64 can silently promote to float64. ``i64`` converts byte reads to a real
# int64 in compiled code (and to a plain ``int`` when running interpreted).
i64: Any = int if getattr(config, "DISABLE_JIT", False) else np.int64
