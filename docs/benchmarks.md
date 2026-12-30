# Benchmarks & Profiling Notes

`gbjit` benchmarks the compiled Numba core against the **identical** Python source executed with `NUMBA_DISABLE_JIT=1`, so every measured speed-up comes purely from native compilation.

## Reproducing locally

```bash
# DMG + CGB workloads, 4-thread scaling, and LLVM IR inspection
uv run python benchmarks/bench.py --all --threads 4 --llvm-summary

# Machine-readable JSON output
uv run python benchmarks/bench.py --all --json

# Benchmark any ROM you own
uv run python benchmarks/bench.py --rom path/to/game.gb --frames 1000
```

CI runs `benchmarks/bench.py --all --frames 200 --baseline-frames 2 --threads 2 --llvm-summary` on every push/PR and publishes the Markdown report to the GitHub Actions job summary.

## Why the compiled core is 30–40x faster

1. **Zero `PyObject` boxing in the hot loop**: `core.run_frames.inspect_llvm()` confirms `0` Python C-API / `PyObject` references inside the compiled frame loop—all registers, memory, and peripheral counters live in flat `uint8`/`int64` NumPy arrays accessed via raw pointer views (`src/gbjit/_views.py`).
2. **Inlined bus & timing helpers (`@jit_inline`)**: `cread`, `cwrite`, `rb`, `tick`, `deliver`, `finish`, and `ppu_step` are inlined at the Numba IR level (`inline="always"`), eliminating per-access function-call and array-descriptor overhead.
3. **Lazy peripheral synchronization**: `timing.py` only counts `ELAPSED` cycles on normal memory accesses and flushes `timer_step`, `ppu_step`, `apu_step`, `dma_step`, and `serial_step` only when an instruction touches I/O/VRAM/OAM or finishes.
4. **PPU next-event fast path**: Outside Mode 3, `ppu_step` is a single integer add and compare against `PPU_NEXT`.
5. **GIL-free multi-session scaling (`nogil=True`)**: Multiple `GameBoy` instances run concurrently across Python threads without contending on the GIL.

## Flamegraph / profiler capture

To inspect native hotspots in the compiled Numba machine code on Linux:

```bash
# Sample native + Python frames with py-spy
py-spy record --native -o flamegraph.svg -- uv run python -m gbjit.bench --frames 3000

# Or dump the full LLVM IR of the frame loop
uv run python -c "from gbjit import GameBoy, build_workload_rom, core; GameBoy(build_workload_rom()).run_frames(1); print(next(iter(core.run_frames.inspect_llvm().values())))"
```
