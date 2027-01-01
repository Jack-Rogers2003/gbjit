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
from typing import ParamSpec, TypeVar, cast

from numba.core.dispatcher import Dispatcher

from ._cache import select_cache_dir

select_cache_dir()

import numpy as np  # noqa: E402
from numba import config, njit  # noqa: E402

P = ParamSpec("P")
R = TypeVar("R")


def jit(func: Callable[P, R]) -> Dispatcher[Callable[P, R]]:
    """Compile ``func`` with the project-wide numba options."""
    return njit(cache=True, nogil=True, error_model="numpy")(func)


def jit_inline(func: Callable[P, R]) -> Dispatcher[Callable[P, R]]:
    """Like :func:`jit`, but inlined into every caller at the numba IR level.

    Used for the tiny bus accessors: passing four array descriptors per call
    costs more than the work done inside them, and LLVM does not always
    inline them on its own.
    """
    return njit(inline="always", cache=True, nogil=True, error_model="numpy")(func)


# ``int(x)`` is a no-op on numba's uint8 values, and uint8/uint64 mixed with
# int64 can silently promote to float64. ``i64`` converts byte reads to a real
# int64 in compiled code (and to a plain ``int`` when running interpreted).
i64: Callable[[np.uint8], int] = cast(
    Callable[[np.uint8], int], int if getattr(config, "DISABLE_JIT", False) else np.int64
)
