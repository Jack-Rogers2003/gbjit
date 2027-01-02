from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

_CACHE_DIR = tempfile.TemporaryDirectory()
os.environ.setdefault("NUMBA_CACHE_DIR", _CACHE_DIR.name)

from gbjit import state  # noqa: E402
from gbjit.romtools import build_rom  # noqa: E402

WASM_DATALAYOUT = "e-m:e-p:32:32-p10:8:8-i64:64-n32:64-S128-ni:1:10:20"
WASM_TRIPLE = "wasm32-unknown-unknown"


def _patch_ir_for_wasm(ir: str) -> str:
    """Strip Python/NRT host wrappers and retarget Numba LLVM IR for ``wasm32``."""
    lines: list[str] = [f'target datalayout = "{WASM_DATALAYOUT}"']
    skip_fn = False
    keep_brace = False
    run_frame_symbol: str | None = None

    for line in ir.splitlines():
        if line.startswith("target datalayout"):
            continue
        if line.startswith("target triple"):
            lines.append(f'target triple = "{WASM_TRIPLE}"')
            continue
        if line.startswith("define ") and ("cpython" in line or "cfunc." in line):
            skip_fn = True
            continue
        if skip_fn:
            if line.startswith("}"):
                skip_fn = False
            continue
        if line.startswith("define ") and ("@NRT_decref(" in line or "@NRT_incref(" in line):
            lines.append(line)
            lines.append("  ret void")
            keep_brace = True
            continue
        if keep_brace:
            if line.startswith("}"):
                lines.append("}")
                keep_brace = False
            continue
        if line.startswith("declare ") and any(
            tok in line for tok in ("@Py", "@numba_", "@NRT_", "@llvm.x86.")
        ):
            continue

        if line.startswith("define ") and "run_frame" in line and run_frame_symbol is None:
            start = line.index("@")
            end = line.index("(", start)
            run_frame_symbol = line[start:end]

        lines.append(line)

    if run_frame_symbol is None:
        raise RuntimeError("Could not locate run_frame symbol in Numba LLVM IR")

    # Keep the Numba-generated run_frame ABI unchanged: its integer arguments
    # are i64, including the arguments that are converted to pointers.
    wrapper = f"""
define i32 @wasm_run_frame(
    i32 %hm, i32 %hrom, i32 %hram, i32 %hs, i32 %rom_n, i32 %ram_n
) local_unnamed_addr {{
 %ret = alloca i64, align 8
 %exc = alloca ptr, align 4
 store ptr null, ptr %exc, align 4
 %hm64 = zext i32 %hm to i64
 %hrom64 = zext i32 %hrom to i64
 %hram64 = zext i32 %hram to i64
 %hs64 = zext i32 %hs to i64
 %rn64 = zext i32 %rom_n to i64
 %ramn64 = zext i32 %ram_n to i64
 %rc = call i32 {run_frame_symbol}(
     ptr %ret, ptr %exc,
     i64 %hm64, i64 %hrom64, i64 %hram64, i64 %hs64, i64 %rn64, i64 %ramn64
 )
 %val = load i64, ptr %ret, align 8
 %val32 = trunc i64 %val to i32
 ret i32 %val32
}}
"""
    lines.append(wrapper)
    patched = "\n".join(lines)

    # Convert common globals to internal linkage for the WebAssembly target.
    patched = re.sub(
        r"(?m)^(@[^=\n]+ = )common\b",
        r"\1internal",
        patched,
    )

    # Normalize LLVM attributes and 64-bit memset for wasm32 / LLVM 18+.
    patched = re.sub(
        r'\s+"(?:target-cpu|target-features|tune-cpu)"="[^"]*"',
        "",
        patched,
    )
    patched = patched.replace(" nocreateundeforpoison", "")
    patched = patched.replace(" captures(none)", " nocapture")
    patched = re.sub(r" captures\([^)]*\)", "", patched)
    patched = re.sub(
        r" initializes\(\([^)]*\)(?:,\s*\([^)]*\))*\)",
        "",
        patched,
    )
    patched = re.sub(r" range\(i\d+\s+-?\d+,\s*-?\d+\)", "", patched)

    patched = patched.replace(
        "declare void @llvm.memset.p0.i64(ptr writeonly nocapture, i8, i64, i1 immarg)",
        "declare void @llvm.memset.p0.i32(ptr writeonly nocapture, i8, i32, i1 immarg)",
    )
    patched = re.sub(
        r"@llvm\.memset\.p0\.i64\(([^,]+),\s*([^,]+),\s*i64\s+(\d+),\s*([^)]+)\)",
        r"@llvm.memset.p0.i32(\1, \2, i32 \3, \4)",
        patched,
    )
    # LLVM 20+ emits 1-arg lifetime intrinsics, while LLVM 18 llc expects 2-arg;
    # they are pure optimization hints (and llc runs at -O0), so drop them.
    patched = re.sub(
        r"(?m)^\s*(?:call|declare)\s+void\s+@llvm\.lifetime\.(?:start|end)\.p0\([^\n]*\n",
        "",
        patched,
    )

    return patched


def emit_wasm_ir(out_ll: Path) -> str:
    """Lower ``core.run_frame`` via Numba (uncached), patch for ``wasm32``, and verify."""
    import llvmlite.binding as llvm

    from gbjit import GameBoy, build_workload_rom, core

    GameBoy(build_workload_rom()).run_frame()
    ir = next(iter(core.run_frame.inspect_llvm().values()))

    patched = _patch_ir_for_wasm(ir)
    mod = llvm.parse_assembly(patched)
    mod.verify()

    out_ll.parent.mkdir(parents=True, exist_ok=True)
    out_ll.write_text(patched, encoding="utf-8")
    return patched


def compile_wasm_object(ll_path: Path, obj_path: Path) -> None:
    """Compile ``ll_path`` to a wasm32 object via ``llc``."""
    llc = shutil.which("llc")
    if llc is None:
        raise RuntimeError("llc must be on PATH (e.g. `sudo apt-get install llvm`)")

    obj_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(
            [
                llc,
                "-march=wasm32",
                "-filetype=obj",
                "-O0",
                "-o",
                str(obj_path),
                str(ll_path),
            ],
            check=True,
        )
    except subprocess.CalledProcessError:
        failed_ir = Path("/tmp/core.failed.ll")
        shutil.copy2(ll_path, failed_ir)
        raise RuntimeError(f"llc failed; reproducing input preserved at {failed_ir}") from None


def compile_and_link_wasm(ll_path: Path, out_wasm: Path) -> None:
    """Compile ``ll_path`` to ``wasm32`` object via ``llc`` and link via ``wasm-ld``."""
    wasm_ld = shutil.which("wasm-ld")
    if wasm_ld is None:
        raise RuntimeError("wasm-ld must be on PATH (e.g. `sudo apt-get install lld`)")

    obj_path = ll_path.with_suffix(".o")
    compile_wasm_object(ll_path, obj_path)

    out_wasm.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            wasm_ld,
            "--no-entry",
            "--export=wasm_run_frame",
            "--initial-memory=16777216",
            "--max-memory=67108864",
            "--global-base=1024",
            "--gc-sections",
            "-O3",
            "-o",
            str(out_wasm),
            str(obj_path),
        ],
        check=True,
    )


def build_demo_rom() -> list[int]:
    """Tiny interactive DMG demo ROM: scrolling gradient + D-pad movable sprite."""
    # Simple 8x8 tile (solid + border) at $8010, OAM sprite 0 at ($FE00..$FE03),
    # reads joypad ($FF00) on VBlank and updates SCX/SCY + sprite X/Y.
    code = bytes(
        [
            0xF3,  # di
            0x3E, 0x00, 0xE0, 0x40,  # ldh (LCDC),a (off)
            # Fill tile 1 at $8010..$801F with a 16-byte checkerboard/box
            0x21, 0x10, 0x80,  # ld hl,$8010
            0x06, 0x08,  # ld b,8
            0x3E, 0xFF, 0x22, 0x3E, 0x81, 0x22, 0x05, 0x20, 0xF7,
            # Write tile 1 into BG map ($9800..$9BFF) in a diagonal pattern
            0x21, 0x00, 0x98,
            0x0E, 0x00,  # ld c,0
            0x79, 0xE6, 0x01, 0x22, 0x0C,  # loop: a=c&1; (hl+)=a; c++
            0x7C, 0xFE, 0x9C, 0x20, 0xF5,  # while h != $9C
            # Place sprite 0 at (Y=80, X=84, tile=1, attr=0)
            0x21, 0x00, 0xFE,
            0x3E, 80, 0x22, 0x3E, 84, 0x22, 0x3E, 0x01, 0x22, 0x3E, 0x00, 0x22,
            # Set palettes BGP=$E4, OBP0=$E4, LCDC=$93 (LCD on, BG+OBJ on, unsigned)
            0x3E, 0xE4, 0xE0, 0x47, 0xE0, 0x48,
            0x3E, 0x93, 0xE0, 0x40,
            # Main frame loop: wait for LY==144
            0xF0, 0x44, 0xFE, 144, 0x20, 0xFA,
            # Scroll SCX gently
            0xF0, 0x43, 0x3C, 0xE0, 0x43,
            # Read D-pad ($FF00 = $20)
            0x3E, 0x20, 0xE0, 0x00, 0xF0, 0x00, 0x2F, 0x47,
            0xCB, 0x40, 0x28, 0x04, 0xFA, 0x01, 0xFE, 0x3C, 0xEA, 0x01, 0xFE,  # right
            0xCB, 0x48, 0x28, 0x04, 0xFA, 0x01, 0xFE, 0x3D, 0xEA, 0x01, 0xFE,  # left
            0xCB, 0x50, 0x28, 0x04, 0xFA, 0x00, 0xFE, 0x3D, 0xEA, 0x00, 0xFE,  # up
            0xCB, 0x58, 0x28, 0x04, 0xFA, 0x00, 0xFE, 0x3C, 0xEA, 0x00, 0xFE,  # down
            # Wait for LY != 144 before next frame
            0xF0, 0x44, 0xFE, 144, 0x28, 0xFA,
            0x18, 0xCB,  # jr main loop
        ]
    )  # fmt: skip
    return list(build_rom(code, title="GBJIT_DEMO"))


def export_layout(out_json: Path) -> None:
    """Write memory offsets and state indices so the browser loader stays in sync."""
    layout = {
        "MEM_SIZE": state.MEM_SIZE,
        "STATE_SIZE": state.STATE_SIZE,
        "FB_BASE": state.FB_BASE,
        "FB_RGB_BASE": state.FB_RGB_BASE,
        "AUDIO_BASE": state.AUDIO_BASE,
        "AUDIO_CAP": state.AUDIO_CAP,
        "SCREEN_W": state.SCREEN_W,
        "SCREEN_H": state.SCREEN_H,
        "R_A": state.R_A,
        "R_F": state.R_F,
        "R_B": state.R_B,
        "R_C": state.R_C,
        "R_D": state.R_D,
        "R_E": state.R_E,
        "R_H": state.R_H,
        "R_L": state.R_L,
        "SP": state.SP,
        "PC": state.PC,
        "CYCLES": state.CYCLES,
        "DIV_COUNTER": state.DIV_COUNTER,
        "PPU_MODE": state.PPU_MODE,
        "PPU_PHASE": state.PPU_PHASE,
        "PPU_NEXT": state.PPU_NEXT,
        "MBC_KIND": state.MBC_KIND,
        "ROM_BANKS": state.ROM_BANKS,
        "RAM_SIZE": state.RAM_SIZE,
        "RAM_ENABLE": state.RAM_ENABLE,
        "MBC_B1": state.MBC_B1,
        "ROM0_OFF": state.ROM0_OFF,
        "ROM1_OFF": state.ROM1_OFF,
        "RAM_OFF": state.RAM_OFF,
        "JOY": state.JOY,
        "SERIAL_IN": state.SERIAL_IN,
        "SERIAL_OUT_READY": state.SERIAL_OUT_READY,
        "SERIAL_OUT_BYTE": state.SERIAL_OUT_BYTE,
        "APU_POWER": state.APU_POWER,
        "APU_WRITE": state.APU_WRITE,
        "CH1": state.CH1,
        "SQ_ON": state.SQ_ON,
        "CGB": state.CGB,
        "SVBK": state.SVBK,
        "VBK": state.VBK,
        "BGP_PAL_BASE": state.BGP_PAL_BASE,
        "OBP_PAL_BASE": state.OBP_PAL_BASE,
        "BUTTONS": state.BUTTONS,
        "DEMO_ROM": build_demo_rom(),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(layout))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("_site/core.wasm"))
    parser.add_argument("--layout", type=Path, default=Path("_site/layout.json"))
    parser.add_argument(
        "--emit-ll",
        type=Path,
        help="only emit and verify the wasm32 LLVM IR",
    )
    parser.add_argument(
        "--emit-obj",
        type=Path,
        help="only emit the wasm32 object file",
    )
    args = parser.parse_args()

    if args.emit_ll:
        emit_wasm_ir(args.emit_ll)
        export_layout(args.layout)
        return

    if args.emit_obj:
        with tempfile.TemporaryDirectory() as tmp:
            ll_path = Path(tmp) / "core.ll"
            emit_wasm_ir(ll_path)
            compile_wasm_object(ll_path, args.emit_obj)
        return

    with tempfile.TemporaryDirectory() as tmp:
        ll_path = Path(tmp) / "core.ll"
        emit_wasm_ir(ll_path)
        compile_and_link_wasm(ll_path, args.out)

    export_layout(args.layout)


if __name__ == "__main__":
    main()
