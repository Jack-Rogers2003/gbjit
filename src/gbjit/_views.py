"""Zero-overhead array views for the compiled core.

Why this exists
---------------
When numba passes a numpy array from one compiled function to another it
increments and decrements the array's reference count (an atomic operation)
around every call. The emulator calls tiny helpers (bus reads, flag updates,
...) several times per instruction with four or five arrays each, and
profiling showed that bookkeeping costing ~25 ns per call - far more than the
helpers themselves.

``numba.carray`` builds an array view straight from a raw pointer. Such a view
has no owning memory-info block, so the reference-count operations compile away
to a null check. The public entry points therefore take *addresses*, create
the views once, and hand them to the (unchanged, array-based) inner code.

The numpy arrays remain owned by :class:`gbjit.GameBoy`, which keeps them alive
for the duration of every call.

With ``NUMBA_DISABLE_JIT=1`` (pure-Python baseline for benchmarks) the entry
points simply receive the arrays themselves and the helpers are identity
functions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import carray, config, types
from numba.core import cgutils
from numba.extending import intrinsic

from ._jit import jit

JIT_ENABLED: bool = not getattr(config, "DISABLE_JIT", False)

if JIT_ENABLED:

    @intrinsic
    def _addr_to_ptr(typingctx, src):  # type: ignore[no-untyped-def]
        sig = types.voidptr(src)

        def codegen(cgctx, builder, sig, args):  # type: ignore[no-untyped-def]
            return builder.inttoptr(args[0], cgutils.voidptr_t)

        return sig, codegen

    @jit
    def u8_view(addr, n):  # type: ignore[no-untyped-def]
        return carray(_addr_to_ptr(addr), (n,), np.uint8)  # ty: ignore[missing-argument]

    @jit
    def i64_view(addr, n):  # type: ignore[no-untyped-def]
        return carray(_addr_to_ptr(addr), (n,), np.int64)  # ty: ignore[missing-argument]

else:

    def u8_view(addr, n):  # type: ignore[no-untyped-def]
        return addr

    def i64_view(addr, n):  # type: ignore[no-untyped-def]
        return addr


def handle(arr: np.ndarray) -> Any:
    """What the compiled entry points should receive for ``arr``."""
    return arr.ctypes.data if JIT_ENABLED else arr
