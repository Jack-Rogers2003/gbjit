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

from collections.abc import Callable
from typing import Any

from numba import njit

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
