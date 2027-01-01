"""Command-line interface: ``gbjit play|test|record|bench|info|serve``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cartridge import Cartridge, CartridgeError
from .precompile import compile_with_console_progress


def _cmd_play(args: argparse.Namespace) -> int:
    from .display import play

    play(args.rom, scale=args.scale, turbo=args.turbo, keybindings=args.keybindings)
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    cart = Cartridge.parse(args.rom.read_bytes())
    for key, value in cart.__dict__.items():
        print(f"{key:>20}: {value}")
    return 0


def _cmd_test(args: argparse.Namespace) -> int:
    from .headless import run_headless

    compile_with_console_progress()

    failures = 0
    for path in args.roms:
        result = run_headless(path.read_bytes(), max_frames=args.max_frames)
        if args.json:
            print(json.dumps({"rom": str(path), **result.to_dict()}))
        else:
            tag = result.status.upper()
            print(
                f"{tag:<8} {path.name:<32} {result.frames:>6} frames  "
                f"{result.fps:>8.0f} fps ({result.realtime_factor:.0f}x realtime)"
            )
            if result.status != "passed" and args.verbose:
                print("    serial:", result.serial.strip().replace("\n", " | "))
        failures += result.status != "passed"
    return 1 if failures else 0


def _cmd_record(args: argparse.Namespace) -> int:
    from .audio import encode_wav, record
    from .emulator import GameBoy

    compile_with_console_progress()
    gb = GameBoy(args.rom.read_bytes())
    samples = record(gb, args.frames)
    args.output.write_bytes(encode_wav(samples))
    seconds = len(samples) / 44100
    print(f"wrote {args.output} ({seconds:.1f} s of stereo audio, {len(samples)} samples)")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from .bench import measure

    compile_with_console_progress()
    data = args.rom.read_bytes() if args.rom else None
    result = measure(data, args.frames)
    print(json.dumps(result, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is not installed. Run: pip install 'gbjit[service]'", file=sys.stderr)
        return 2
    import os

    compile_with_console_progress()  # so the first request is not the one that waits
    os.environ.setdefault("GBJIT_DATA_DIR", str(args.data_dir))
    uvicorn.run("gbjit.service.app:app_factory", factory=True, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gbjit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("play", help="open a window and play a ROM")
    p.add_argument("rom", type=Path)
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--turbo", action="store_true", help="do not limit to 59.7 fps")
    p.add_argument(
        "--keybindings", type=Path, help="JSON file mapping Game Boy actions to pygame key names"
    )
    p.set_defaults(func=_cmd_play)

    p = sub.add_parser("info", help="print cartridge header information")
    p.add_argument("rom", type=Path)
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser("test", help="run test ROMs headlessly; exit 1 unless all pass")
    p.add_argument("roms", type=Path, nargs="+")
    p.add_argument("--max-frames", type=int, default=3600)
    p.add_argument("--json", action="store_true", help="one JSON object per ROM")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=_cmd_test)

    p = sub.add_parser("record", help="run a ROM headlessly and save its audio as a WAV file")
    p.add_argument("rom", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("out.wav"))
    p.add_argument("--frames", type=int, default=600, help="frames to run (60 frames is 1 s)")
    p.set_defaults(func=_cmd_record)

    p = sub.add_parser("bench", help="measure emulation speed")
    p.add_argument("rom", type=Path, nargs="?")
    p.add_argument("--frames", type=int, default=600)
    p.set_defaults(func=_cmd_bench)

    p = sub.add_parser("serve", help="start the HTTP service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (CartridgeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
