# gbjit

**A Game Boy emulator whose hot loop compiles to native code, wrapped in an HTTP service, a headless test-ROM runner and a full CI pipeline.**

Written in Python. The CPU, timer, PPU and memory bus run as numba-compiled machine code, and everything around them (ROM library, save-state storage, REST API, CLI, tests, container image) is ordinary, typed, linted Python.

<table>
  <tr>
    <td align="center"><img src="docs/dmg-acid2.png" alt="dmg-acid2 rendered by gbjit" width="320"></td>
    <td align="center"><img src="docs/cpu_instrs.png" alt="Blargg cpu_instrs output" width="320"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>dmg-acid2</b>: pixel-identical to the reference image</sub></td>
    <td align="center"><sub><b>cpu_instrs</b>: all 11 CPU test ROMs pass</sub></td>
  </tr>
</table>

## Highlights

- **Cycle-accurate core.** Passes all eleven Blargg `cpu_instrs` ROMs, the combined `cpu_instrs` ROM (which also exercises MBC1 bank switching), `instr_timing`, **`mem_timing`, `mem_timing-2` and `interrupt_time`** (every memory access lands on its exact machine cycle, and interrupt dispatch takes the right time at both CPU speeds), and **all 66 DMG/generic Mooneye acceptance tests** (including all 12 PPU tests, all 23 `*_timing` tests, all 13 timer tests, OAM DMA, serial clock alignment, `ei_sequence`, `ie_push`, and unused HWIO), and renders `dmg-acid2` and `cgb-acid2` with **zero differing pixels** against the published references.
- **Native-speed execution.** Roughly **29-41x faster than the same source run as plain Python**, and 13-14x real-time on a single shared cloud vCPU (see [Performance](#performance)). Compile cost is paid once and cached.
- **Full 4-channel audio.** All four channels (two pulse with sweep, wave, noise), envelopes, length counters, panning and mixing, rendered in the compiled core. It passes all 12 Blargg `dmg_sound` and all 12 `cgb_sound` accuracy ROMs, plays live through pygame, and can be recorded headlessly to a WAV file (`gbjit record`).
- **HTTP emulation service.** A FastAPI service with a persistent ROM library, in-memory emulation sessions, button input, PNG screenshots, save-state storage and headless test-ROM runs. State lives in SQLite plus atomically written blobs.
- **Headless test runner.** `gbjit test rom.gb` runs a ROM with no window, reads the verdict from the serial port, and exits non-zero on failure. CI uses it against real hardware test ROMs.
- **Automated verification.** ruff, [ty](https://github.com/astral-sh/ty), a Python 3.11-3.13 test matrix, hardware test ROMs, WASM compilation, and a container build with a live smoke test.
- **Live browser demo (GitHub Pages).** At deploy time, [`scripts/build_wasm.py`](scripts/build_wasm.py) lowers the exact Numba `@njit` LLVM IR of `core.run_frame` to `wasm32` (`core.wasm`, never checked into git) and serves it with [`docs/index.html`](docs/index.html) for 60 fps in-browser play of `.gb`/`.gbc` ROMs with `AudioWorklet` WebAudio, a built-in demo ROM, IndexedDB `.sav` SRAM and save-state persistence, WebSocket link-cable multiplayer (`WS /link/{room}`), touch controls, remappable keyboard bindings, and gamepad support.
- **Comprehensive test suite.** 320+ tests, including a check that the compiled core and the pure-Python interpretation of the same source agree bit for bit.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone <this repo> && cd gbjit
uv sync --all-extras          # creates .venv with exact, locked versions
uv run gbjit --help           # or activate .venv and run gbjit directly
```

> **First run is slow once.** numba compiles the core on first use (about 20-60 s depending on the machine) and caches the machine code on disk. Later runs start in under a second. While it compiles you see a spinner (in a window for `gbjit play`, on one terminal line for the other commands) instead of a frozen program, and the window keeps answering the operating system, so it is never flagged "not responding". See [Design decisions](#design-decisions) below.

### Play a game

You supply the ROM (none are included or distributed):

```bash
uv run gbjit play path/to/your-game.gb            # --scale 3, --turbo to uncap the frame rate
```

| Key | Action | Key | Action |
|---|---|---|---|
| Arrow keys | D-pad | `Enter` | Start |
| `X` | A | `Backspace` / `Right Shift` | Select |
| `Z` | B | `Tab` | Toggle turbo |
| `F5` / `F9` | Quick save / load state | `Esc` | Quit |

USB gamepads use the D-pad or left stick, A/B, Back/Select, Start, and left shoulder to rewind. Hold `R` or left shoulder to rewind (up to five seconds). Keyboard controls can be remapped with `--keybindings keys.json`; the JSON maps actions to key names, for example `{"right":"d", "left":"a", "up":"w", "down":"s", "a":"j", "b":"k", "start":"enter", "select":"right shift", "rewind":"r"}`. Actions omitted from a custom file are unbound.

Battery-backed cartridge RAM is saved next to the ROM as `.sav` and reloaded automatically.

### Run the hardware test ROMs

```bash
uv run python scripts/fetch_test_roms.py     # downloads community test ROMs into tests/roms/
uv run gbjit test $(ls tests/roms/*.gb | grep -v dmg-acid2) -v
```

```
PASSED   01-special.gb                       137 frames       838 fps (14x realtime)
PASSED   02-interrupts.gb                     37 frames      1140 fps (19x realtime)
...
PASSED   cpu_instrs.gb                      3197 frames       958 fps (16x realtime)
PASSED   instr_timing.gb                      37 frames      1188 fps (20x realtime)
```

### Record audio

```bash
uv run gbjit record game.gb -o out.wav --frames 600   # 10 s of stereo audio, no window needed
```

### Run the service

```bash
uv run gbjit serve --data-dir data            # http://127.0.0.1:8000  (interactive docs at /docs)
```

### Run it in a container

```bash
docker compose up --build              # or: docker build -t gbjit . && docker run -p 8000:8000 -v gbjit-data:/data gbjit
curl localhost:8000/health
```

The image installs the locked dependencies with uv, compiles the emulator core at build time and bakes the machine code in. It runs as a non-root user, keeps all state under the `/data` volume, and has a health check.

### Use it as a library

```python
from gbjit import GameBoy

gb = GameBoy(open("game.gb", "rb").read())
gb.press("start")
gb.run_frames(60)  # one call into compiled code for all 60 frames
gb.release("start")
rgb = gb.rgb()  # (144, 160, 3) uint8 numpy array
blob = gb.save_state()  # compressed snapshot; gb.load_state(blob) restores it
```

## The service

Everything is plain HTTP and JSON (screenshots are PNG). Interactive OpenAPI docs are served at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Browser-based WebSocket client for remote sessions |
| `POST` | `/roms` | Upload a ROM (raw body). Validated, content-addressed, idempotent |
| `GET` / `DELETE` | `/roms`, `/roms/{id}` | List, inspect, delete (deleting a ROM also deletes its states) |
| `POST` | `/roms/{id}/run?frames=N` | **Headless run**: returns the serial output, a pass/fail verdict, fps and a screen hash |
| `GET` | `/roms/{id}/screenshot` | PNG of the screen after N frames |
| `GET` | `/roms/{id}/audio.wav` | Stereo 44.1 kHz WAV of the first N frames of audio |
| `POST` | `/sessions` | Start an emulation session (optionally from a stored state) |
| `POST` | `/sessions/{sid}/step` | Press/release buttons and advance N frames |
| `GET` | `/sessions/{sid}/screen.png` | Current screen |
| `WS` | `/sessions/{sid}/stream` | Stream raw 160x144 RGB24 frames for JSON step/input messages |
| `WS` | `/link/{room}` | Relay serial link-cable bytes between two browser/remote peers |
| `POST` | `/sessions/{sid}/states` | **Save the session** to storage |
| `POST` | `/sessions/{sid}/load` | Restore a stored state into the session |
| `GET` / `DELETE` | `/states/{id}`, `/roms/{id}/states` | Download, list, delete saved states |

A complete tour:

```bash
# Upload, then run headlessly
ROM=$(curl -s -X POST --data-binary @game.gb -H 'Content-Type: application/octet-stream' localhost:8000/roms | jq -r .id)
curl -s -X POST "localhost:8000/roms/$ROM/run?frames=600" | jq

# Interactive session: press Start, run 30 frames, snapshot, look at the screen
SID=$(curl -s -X POST localhost:8000/sessions -H 'Content-Type: application/json' -d "{\"rom_id\":\"$ROM\"}" | jq -r .id)
curl -s -X POST localhost:8000/sessions/$SID/step -H 'Content-Type: application/json' -d '{"frames":30,"press":["start"]}'
curl -s -X POST localhost:8000/sessions/$SID/states -H 'Content-Type: application/json' -d '{"name":"title screen"}'
curl -s -o screen.png "localhost:8000/sessions/$SID/screen.png?scale=4"
```

Configuration is via environment variables: `GBJIT_DATA_DIR`, `GBJIT_MAX_SESSIONS` (16), `GBJIT_SESSION_TTL` seconds (900) and `GBJIT_MAX_FRAMES` per request (18000).

### Service design decisions

- **Content-addressed ROMs.** A ROM's id is the prefix of its SHA-256, so uploading the same file twice is idempotent (`200` instead of `201`) and states can be tied to the exact image they came from.
- **SQLite for metadata, files for blobs.** No external database to operate. Blob writes are atomic (temp file + `os.replace`), foreign keys cascade deletes, and every call uses a short-lived connection so the storage class is safe across request threads.
- **Save states are validated on load.** Each snapshot embeds the ROM hash, a format version and array shapes; loading a state into the wrong ROM, or a corrupt blob, is a `422`, never a crash.
- **Parallel sessions that actually run in parallel.** Request handlers are synchronous and run on a thread pool. The compiled core releases the GIL (`nogil=True`), so concurrent sessions can use multiple cores. Each session has its own lock; different sessions never contend.
- **Bounded resources.** Upload size cap, per-request frame cap, a session limit (`429`) and idle-session expiry keep a public instance from being trivially exhausted.

## Architecture

```mermaid
flowchart LR
    subgraph Frontends
        CLI["CLI: play / test / record / bench / info / serve"]
        API["FastAPI service"]
        PG["pygame window"]
    end
    subgraph Python["Python wrapper (GameBoy)"]
        W["input, save states, RGB LUT, serial log"]
    end
    subgraph Core["Compiled core (numba)"]
        direction TB
        L["run_frame loop"] --> CPU["CPU decode + execute"]
        L --> T["timer"]
        L --> P["PPU pixel renderer"]
        CPU <--> BUS["bus: MBC/CGB banking + I/O"]
        P <--> BUS
    end
    subgraph State["Flat numpy arrays"]
        M["mem (uint8)"]
        S["state vector (int64)"]
        R["rom / cart RAM / framebuffer"]
    end
    CLI --> W
    API --> W
    PG --> W
    W -- "one call per frame or batch" --> L
    Core <--> State
    API --> ST[("SQLite + blob files")]
```

| Module | Responsibility |
|---|---|
| `cpu.py` | LR35902 instruction decode and execute, interrupts, HALT (incl. the HALT bug), EI delay |
| `mmu.py` | Address decoding, MBC1/MBC2/MBC3/MBC5/MBC6/MBC7/HuC1/HuC3 banking, CGB VRAM/WRAM banking, HDMA/GDMA, I/O registers, OAM DMA, serial capture |
| `rtc.py` | MBC3 real-time clock: latching, halt, day carry |
| `apu.py` | Sound: pulse, wave and noise channels, frame sequencer, mixing, sample ring buffer |
| `audio.py` | Recording audio from a running machine, WAV encoding |
| `ppu.py` | Mode timing, STAT/VBlank interrupts, pixel-by-pixel Mode 3 rendering, CGB palettes and attributes |
| `timer.py` | DIV/TIMA with falling-edge semantics and the 4-cycle overflow delay |
| `timing.py` | Per-memory-access timing: when peripherals are brought up to date inside an instruction (and the half-rate PPU/APU clock in double speed) |
| `core.py` | The frame loops. The only functions Python calls in the hot path |
| `_views.py` | Zero-overhead array views (see below) |
| `emulator.py` | `GameBoy`: Python-facing wrapper, save states, input, DMG LUT / CGB RGB output |
| `link.py` | `LinkCable`: lockstep serial byte exchange between two `GameBoy` instances |
| `headless.py`, `mooneye.py`, `cli.py`, `display.py` | Blargg/serial test runner, Mooneye register-verdict runner, CLI, pygame front-end |
| `precompile.py`, `_cache.py`, `_jit.py` | Child-process first-run compilation with spinner, source-hashed cache dir, JIT decorators |
| `service/` | REST API, SQLite/blob storage, session manager |

## Performance

### Results

Measured with `uv run python benchmarks/bench.py` on a **single shared cloud vCPU** (a deliberately modest machine; expect a modern desktop to be several times faster). The baseline is the *identical source code* run with `NUMBA_DISABLE_JIT=1`, so the difference is purely compilation.

| Workload | Pure Python | Compiled | Speed-up | Compiled vs. real hardware |
|---|---:|---:|---:|---:|
| Synthetic ALU/memory loop, LCD on | 19 fps | 772 fps | **41x** | 13x real-time |
| Blargg `cpu_instrs` (real ROM) | 30 fps | 858 fps | **29x** | 14x real-time |

A Game Boy runs at 59.7 fps, so anything above 1x is full speed. Run-to-run variance on a shared machine is around 30%. Cold start (compile) is about 20-60 s; with the on-disk cache it is under a second.

Reproduce: `uv run python benchmarks/bench.py [--rom game.gb] [--threads 4]`.

### Design decisions

**1. All state lives in flat typed arrays.**
Registers, counters, MBC state and every other scalar sit in one `int64` vector indexed by named constants; the address space is one `uint8` array. There are no objects, dictionaries or strings in the compiled code, and the constants are baked into the machine code as literals. As a bonus, a save state is just a compressed dump of a few arrays.

**2. The Python interpreter is out of the hot loop entirely.**
`run_frame`/`run_frames` loop over instructions, timer and PPU inside compiled code. Python is entered once per frame when playing, or once per *batch* of frames for headless runs and the service. The per-instruction cost is a handful of loads and branches.

**3. Raw-pointer array views to eliminate reference counting (the biggest single win).**
Profiling showed that passing numpy arrays between compiled functions costs an atomic reference-count increment and decrement per array per call. A trivial helper taking two arrays measured **26.7 ns per call**, far more than the work inside it, and the emulator makes several such calls per instruction. The fix is `numba.carray`: the public entry points receive raw addresses, build array views once, and hand those down. Views built from a pointer have no owning memory block, so the refcount traffic compiles away: the same call measured **0.6 ns**. See [`_views.py`](src/gbjit/_views.py). The `GameBoy` object keeps the real arrays alive for the duration of each call, and under `NUMBA_DISABLE_JIT=1` the helpers degrade to identity functions.

**4. Opcodes are decoded from bit fields, not a 256-entry table.**
The instruction set is regular (`x = op>>6`, `y = (op>>3)&7`, `z = op&7`), so a few small branches cover everything. The compiled function stays small (instruction-cache friendly), compiles in seconds instead of minutes, and avoids an indirect jump per instruction.

**5. Bank switching is resolved at write time, not read time.**
Whenever a banking register changes, `mbc_update` recomputes plain byte offsets into the ROM and RAM arrays. A ROM read is then one add and one load.

**6. Timer and PPU do almost no per-instruction work.**
The timer is advanced lazily: after each instruction it computes how many times the selected counter bit fell using two shifts, rather than ticking every cycle. The PPU keeps a single "cycles until something happens" threshold, so the common case after an instruction is one add and one compare; the mode-transition logic only runs at line boundaries.

**7. Pixel-by-pixel Mode 3 rendering with zero allocation.**
Timing and drawing are coordinated per dot. Outside Mode 3, the PPU jumps straight to the next phase boundary (OAM scan, HBlank, VBlank). Inside Mode 3, pixels are emitted dot-by-dot using the live PPU registers (`LCDC`, `SCX`, `SCY`, `BGP`, `OBP0`, `OBP1`, `WX`, `WY`) so mid-line raster effects work, while sprite lists and CGB palettes/VRAM banks live inside the main memory array so the render path allocates nothing. DMG frames use a four-entry lookup table outside the core, and CGB frames write 15-bit RGB directly.

**8. Selective inlining, measured.**
Small helpers on the hot path (bus read, operand access, push/pop, ALU) are inlined at the numba IR level. That trades compile time (about 8 s to about 20 s cold) for a further speed-up, and it pays off because the compile cost is cached.

**9. Compilation is a one-time cost, and a deployable one.**
Compiled code is cached on disk (`cache=True`). The Docker image runs a warm-up at build time and sets `NUMBA_CPU_NAME=generic` so the cached machine code is valid on any x86-64 host (about 4% slower than host-tuned code, versus a full recompile whenever the image lands on a different CPU model).

**10. The real-time clock costs the hot loop nothing.**
The MBC3 clock runs on *emulated* time (4,194,304 cycles per second) and is evaluated lazily: the elapsed cycles are folded in only when a game reads, writes or latches an RTC register. That keeps it deterministic (headless runs, tests and save states always agree) and adds no per-instruction work. `.sav` files for clock cartridges carry the standard 48-byte footer with a wall-clock timestamp, so the clock catches up for the time the game was switched off.

**11. Audio is lazy, anti-aliased and integer-only.**
The sound unit adds each instruction's cycles to a counter and does real work only about once per output sample, or just before a game touches an audio register, so register reads and writes still see the right moment. Each channel's level is *integrated* over every cycle of an output sample (a box filter) rather than point-sampled, so high pitches do not alias into noise. Samples go through a DC-blocking filter into a ring buffer that lives inside the main memory array, with no allocation and no floating point in the loop. Python drains the buffer once per frame. In the player, the next frame is only run once the previous frame's audio has started playing, so audio paces emulation instead of drifting against a wall clock.

**12. Memory accesses land on their exact cycle, at almost no cost.**
Each CPU read or write takes one machine cycle, and the timer, PPU and APU run in between. Advancing them after every access would be slow, so the CPU only *counts* cycles (one add per access) and brings the peripherals up to date lazily: just before an access to the I/O range, where the exact cycle can be observed, and once more at the end of the instruction. Everything else, which is nearly every access, never pays for it. The result is exact (`mem_timing` and `mem_timing-2` pass) and costs roughly 15-20% in speed, after inlining the per-instruction wrappers recovered most of an initial 30% loss.

**13. Compile in a child process, and keep the bus accessors out of line.**
The first run compiles for tens of seconds. A program that does nothing visible for that long looks hung, and a window that stops handling events is flagged "not responding" by the operating system. The launcher therefore compiles in a *child process* (`python -c ...`): the parent only watches it, so it can animate a spinner and answer window events, and nothing competes with the compiler for the GIL. When the child finishes the cache is warm and the parent loads it in under a second. A marker file named after the source hash records "warm", so later runs skip all of this; `gbjit.ensure_compiled(on_tick)` exposes it for library users. Separately, profiling the compile showed that inlining the CPU's bus read/write helpers at every call site (about 30 per accessor) doubled the compile time *and* made the emulator roughly 70% slower on the same machine, so they are now ordinary calls: compile dropped from about 100 s to about 40 s on a slow machine, and the emulator got faster.

**14. Parallel by construction.**
`nogil=True` on every compiled function means emulator sessions on different threads can run concurrently. (`benchmarks/bench.py --all --threads 4 --llvm-summary` benchmarks DMG and CGB workloads, multi-thread scaling, and `core.run_frames` LLVM IR; see [docs/benchmarks.md](docs/benchmarks.md) for profiling and flamegraph notes.)

**15. The same code is also an interpreter.**
With `NUMBA_DISABLE_JIT=1` the core runs as plain Python, which gives an honest baseline for benchmarks and a core you can step through in a debugger (there is a VS Code launch configuration for it). A test asserts that the compiled and interpreted runs produce identical output, which also guards against numba integer-typing surprises.

**16. Two numba traps, designed out.**
First, `int(x)` on a numba byte is a no-op, and mixing unsigned bytes with signed ints can silently promote to float64. All byte reads go through an explicit `i64()` conversion (a real int64 when compiled, a plain `int` when interpreted). Second, numba only invalidates a cached function when its *own* file changes, so a stale kernel can survive an edit to a file it calls into (this really happened during development). The cache directory is therefore named after a hash of the package source.

### Optimisation log

Each step measured on the same ROM (`09-op r,r`) on the same machine; the machine is noisy, so read the ratios rather than the absolute numbers.

| Step | Frames/s | x real-time |
|---|---:|---:|
| First working version (arrays passed between compiled functions) | 353 | 5.9x |
| Refresh STAT only when a mode or line changes | 382 | 6.4x |
| Inline the bus-read helper | 440 | 7.4x |
| Pointer-backed array views (no refcount traffic) | 1,096 | 18.3x |
| Inline CPU helpers + PPU "next event" fast path | 1,532 | 25.6x |

## Accuracy and known limitations

Targets both the original DMG Game Boy and Game Boy Color (CGB). Honest scope:

- **Timing is exact per memory access, not per clock tick.** Accesses happen at the start of their machine cycle, which is what the `mem_timing` ROMs measure. Sub-cycle effects (such as exactly when within a cycle the PPU latches a register) are not modelled.
- **Audio is accurate for normal use, not to the cycle.** It passes all twelve `dmg_sound` ROMs, including wave-RAM access while the channel plays and the original hardware's wave-RAM corruption on retrigger. The wave-RAM access windows were calibrated against those test ROMs rather than derived from hardware documentation, so they are correct for what the ROMs measure and less certain beyond it. There is no analogue filtering beyond DC blocking, and audio playback itself has only been verified headlessly (recorded waveforms and spectra), not through a speaker.
- **The PPU is phase-accurate and renders Mode 3 pixel-by-pixel.** Mode timing, the LY and LY=LYC edges (including `LY=153` reading `0` after four dots), VRAM/OAM locking (reads and writes lock at slightly different dots), the first line after LCD-on, the extra mode 2 STAT interrupt at VBlank, mode 3's growth with SCX, sprites, and the window's 6-dot penalty, and mid-line register writes (`LCDC`, `SCX`, `SCY`, `BGP`, `OBP0`, `OBP1`, `WX`, `WY`) are all modelled. The edge positions were calibrated against the Mooneye ROMs rather than derived from hardware documentation.
- **Mooneye acceptance suite.** All 66 DMG-ABC and generic Mooneye acceptance ROMs pass (PPU, timer, CPU/instruction timing, OAM DMA, interrupts, serial, bits, and DMG-ABC boot state). The 10 boot-state ROMs for other hardware revisions (`dmg0`, `mgb`, `sgb`, `sgb2`) are not targeted.
- **MBC1, MBC2, MBC3 (including the real-time clock), MBC5, MBC6, MBC7 (93LC56 EEPROM + centered accelerometer), HuC1 and HuC3 are supported.** Unsupported cartridge types are rejected with a clear error.
- **Game Boy Color is supported.** CGB-only (`0xC0`) and CGB-enhanced (`0x80`) cartridges boot in CGB mode with double-speed switching (`KEY1` + `STOP`), VRAM banking (`VBK`), WRAM banking (`SVBK` + echo RAM), 15-bit BG/OBJ colour palettes (`BCPS`/`BCPD`, `OCPS`/`OCPD`), CGB tile/window attributes, OAM-index vs `OPRI` sprite priority, and GDMA/HBlank DMA (`HDMA1`–`HDMA5`). DMG-only cartridges run in DMG mode so existing DMG hardware tests stay bit-identical.

## Testing

```bash
uv run pytest            # 320+ tests (including hardware ROMs if fetched), about 10 s once compiled
uv run pytest -m blargg  # real hardware test ROMs (after uv run python scripts/fetch_test_roms.py)
```

| Layer | What it covers |
|---|---|
| CPU | Randomised ALU checks against a reference model for all eight operations; flags, DAA, 16-bit arithmetic, per-instruction cycle counts, EI delay, interrupt priority, HALT and the HALT bug |
| First-run compile | Warm/cold detection keyed to the source hash, the child-process compile (progress ticks, failure reporting, abort on window close, fallback when a child cannot start), the terminal spinner (animated on a TTY, one plain line otherwise), the window spinner, and a real cold compile that must leave a warm cache |
| PPU timing | LCD-on first line, STAT mode and LY/LYC flag edges, VRAM/OAM locking per phase for reads and writes, mode 3 length with SCX and sprites, the VBlank mode-2 STAT source, LYC flag retention while the LCD is off |
| Timer / PPU | DIV/TIMA frequencies and overflow interrupts; tile, scroll, window, sprite priority/flip/8x16, the 10-sprites-per-line limit, STAT/LYC interrupts, LCD on/off |
| Cartridge | Header parsing, validation, MBC1/2/3/5/6/7 and HuC1/HuC3 banking, RAM enable/EEPROM, echo RAM |
| Audio | Pitch of each channel measured by FFT of the recorded output, duty cycles, envelopes (up and down), length counters, sweep and its overflow, panning, master volume, power-off, register masks, sample rate vs emulated time, ring-buffer overflow, determinism across save states |
| Real-time clock | Latching, field rollover, sticky day carry, halt, register writes, save-state and `.sav` round trips, offline catch-up |
| Save states | Determinism after restore, wrong-ROM and corrupt-blob rejection |
| Service | Storage lifecycle and cascades, every API route, error codes, limits |
| Double speed & CGB | KEY1 register, switching via STOP, CGB/CGB-enhanced boot identity, frame length doubling while audio stays real-time, timer counting CPU cycles at either speed, VRAM/WRAM banking, BG/OBJ colour palettes, tile attributes, OAM/`OPRI` priority, GDMA & HBlank DMA |
| Access timing | Every memory read and write observed at its exact cycle through the DIV counter; high-then-low stack push ordering; OAM DMA 1 M-cycle startup delay, 160-cycle transfer, and OAM blocking; TIMA overflow delay and its cancellation; an invariant over all 512 opcodes that per-access cycles never exceed the reported total |
| Hardware ROMs | Blargg `cpu_instrs` (individual and combined), `instr_timing`, `mem_timing`, `mem_timing-2`, `interrupt_time`, all twelve `dmg_sound` and all twelve `cgb_sound` ROMs, all 66 DMG/generic Mooneye acceptance ROMs, `dmg-acid2` and `cgb-acid2` screen hashes |
| Equivalence | Compiled core vs. pure-Python interpretation of the same source |

Test ROMs are downloaded by a script and never committed.

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs four parallel stages gated on lint:

1. **Lint and types**: `ruff check`, `ruff format --check`, `ty check`, all via `uv run` against the committed `uv.lock`.
2. **Test suite** on Python 3.11, 3.12 and 3.13: caches compiled Numba kernels and community test ROMs, then runs the full `pytest -q -n auto` suite plus `gbjit test` on every matrix version.
3. **Benchmark report**: runs `benchmarks/bench.py --all --frames 200 --baseline-frames 2 --threads 2 --llvm-summary` across DMG and CGB workloads and publishes the Markdown table and LLVM IR summary to the job summary.
4. **WASM build**: verifies `scripts/build_wasm.py` compiles and links `core.wasm` from Numba's LLVM IR via `llc` + `wasm-ld`.
5. **Container**: builds the image and smoke-tests the running service's `/health` endpoint.

Separately, [`.github/workflows/pages.yml`](.github/workflows/pages.yml) builds `core.wasm` and deploys [`docs/index.html`](docs/index.html) to GitHub Pages on push to `main`.

## Project layout

```
src/gbjit/
  cpu.py  mmu.py  ppu.py  timer.py  apu.py  rtc.py  timing.py  core.py   compiled emulation core
  _views.py  _jit.py  _cache.py  state.py                                array views, jit flags, cache key, state layout
  emulator.py  cartridge.py  romtools.py  audio.py  link.py             Python-facing API, header parsing, test-ROM builders, WAV recording, link cable
  headless.py  mooneye.py  bench.py  png.py  precompile.py               test runners, benchmark, PNG encoder, first-run compiler
  cli.py  display.py                                                     command line and pygame front-end
  service/  app.py  storage.py  sessions.py                              HTTP service
tests/  benchmarks/  scripts/build_wasm.py  docs/index.html  docs/benchmarks.md
Dockerfile  docker-compose.yml  Makefile  pyproject.toml  uv.lock
```

## Development

```bash
make install     # uv sync --all-extras
make check       # ruff + ty + pytest
make fmt         # apply ruff fixes and formatting
make test-roms   # fetch and run the hardware test ROMs
make bench       # pure Python vs compiled
make clean       # remove tool caches
```

VS Code: open the folder and accept the recommended extensions (Python, Ruff, ty). Format-on-save, pytest discovery and debug configurations for `play` and `serve` are preconfigured, including one that runs the core as plain Python so you can set breakpoints inside the CPU.

> **Cache note.** Compiled code is cached under `~/.cache/gbjit/numba/<source hash>` (override with `GBJIT_CACHE_DIR`, or set `NUMBA_CACHE_DIR` to take full control). The directory name changes whenever any source file changes, so a stale kernel can never be reused after an edit.


## Legal

No commercial ROMs are included or distributed; use ROMs you own. The community test ROMs fetched by the script belong to their respective authors. gbjit is released under the MIT License.
