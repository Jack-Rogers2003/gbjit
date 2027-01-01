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

from collections.abc import Callable
from ctypes import c_void_p
from typing import cast, overload

import numpy as np
from llvmlite import ir
from numba import carray, config, types
from numba.core import cgutils
from numba.core.base import BaseContext
from numba.core.typing.context import Context
from numba.core.typing.templates import Signature
from numba.extending import intrinsic
from numpy.typing import NDArray

from ._jit import jit

JIT_ENABLED: bool = not getattr(config, "DISABLE_JIT", False)

if JIT_ENABLED:

    @intrinsic
    def _addr_to_ptr(
        typingctx: Context,
        src: types.Type,
    ) -> tuple[
        Signature, Callable[[BaseContext, ir.IRBuilder, Signature, tuple[ir.Value, ...]], ir.Value]
    ]:
        sig = types.voidptr(src)

        def codegen(
            cgctx: BaseContext,
            builder: ir.IRBuilder,
            sig: Signature,
            args: tuple[ir.Value, ...],
        ) -> ir.Value:
            return cast(ir.Value, builder.inttoptr(args[0], cgutils.voidptr_t))

        return sig, codegen

    _addr_to_ptr_call: Callable[[int], c_void_p] = cast(Callable[[int], c_void_p], _addr_to_ptr)


@jit
def u8_view(addr: int | NDArray[np.uint8], n: int) -> NDArray[np.uint8]:
    if isinstance(addr, int):
        return carray(_addr_to_ptr_call(addr), (n,), np.uint8)
    return addr


@jit
def i64_view(addr: int | NDArray[np.int64], n: int) -> NDArray[np.int64]:
    if isinstance(addr, int):
        return carray(_addr_to_ptr_call(addr), (n,), np.int64)
    return addr


@overload
def handle(arr: NDArray[np.uint8]) -> int | NDArray[np.uint8]: ...


@overload
def handle(arr: NDArray[np.int64]) -> int | NDArray[np.int64]: ...


def handle(
    arr: NDArray[np.uint8] | NDArray[np.int64],
) -> int | NDArray[np.uint8] | NDArray[np.int64]:
    """What the compiled entry points should receive for ``arr``."""
    return arr.ctypes.data if JIT_ENABLED else arr
