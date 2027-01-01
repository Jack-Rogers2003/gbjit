"""Download freely distributable community test ROMs into ``tests/roms/``.

They are not committed to the repository. Works cross-platform (Windows,
macOS, Linux) using only the Python standard library.
"""

from __future__ import annotations

import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "tests" / "roms"
BASE = "https://raw.githubusercontent.com/retrio/gb-test-roms/master"

CPU_INSTRS = [
    "01-special",
    "02-interrupts",
    "03-op%20sp,hl",
    "04-op%20r,imm",
    "05-op%20rp",
    "06-ld%20r,r",
    "07-jr,jp,call,ret,rst",
    "08-misc%20instrs",
    "09-op%20r,r",
    "10-bit%20ops",
    "11-op%20a,(hl)",
]

DMG_SOUND = [
    "01-registers",
    "02-len%20ctr",
    "03-trigger",
    "04-sweep",
    "05-sweep%20details",
    "06-overflow%20on%20trigger",
    "07-len%20sweep%20period%20sync",
    "08-len%20ctr%20during%20power",
    "09-wave%20read%20while%20on",
    "10-wave%20trigger%20while%20on",
    "11-regs%20after%20power",
    "12-wave%20write%20while%20on",
]

CGB_SOUND = [
    *DMG_SOUND[:-1],
    "12-wave",
]

TIMING_PATHS = [
    "mem_timing/individual/01-read_timing.gb",
    "mem_timing/individual/02-write_timing.gb",
    "mem_timing/individual/03-modify_timing.gb",
    "mem_timing/mem_timing.gb",
    "mem_timing-2/rom_singles/01-read_timing.gb",
    "mem_timing-2/rom_singles/02-write_timing.gb",
    "mem_timing-2/rom_singles/03-modify_timing.gb",
]

MOONEYE_ZIP_URL = (
    "https://github.com/c-sp/game-boy-test-roms/releases/download/v7.0/game-boy-test-roms-v7.0.zip"
)
MOONEYE_EXCLUDED_SUFFIXES = ("-dmg0.gb", "-mgb.gb", "-sgb.gb", "-sgb2.gb", "-S.gb")


def _download(url: str, out: Path, label: str | None = None) -> None:
    if out.exists() and out.stat().st_size > 0:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"fetching {label or url}")
    tmp = out.with_suffix(out.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:
            shutil.copyfileobj(resp, f)
        tmp.replace(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _fetch_mooneye() -> None:
    ppu_dir = DEST / "mooneye" / "ppu"
    acc_dir = DEST / "mooneye" / "acceptance"
    ppu_dir.mkdir(parents=True, exist_ok=True)
    acc_dir.mkdir(parents=True, exist_ok=True)
    if any(ppu_dir.glob("*.gb")) and any(acc_dir.glob("*.gb")):
        return

    print("fetching Mooneye ROMs")
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = Path(tmpdir) / "mooneye.zip"
        _download(MOONEYE_ZIP_URL, zip_path, "Mooneye v7.0 archive")
        with zipfile.ZipFile(zip_path) as zf:
            acc_prefix = "mooneye-test-suite/acceptance/"
            ppu_prefix = "mooneye-test-suite/acceptance/ppu/"
            for info in zf.infolist():
                name = info.filename
                if info.is_dir() or not name.endswith(".gb"):
                    continue
                if name.startswith(ppu_prefix) and "/" not in name.removeprefix(ppu_prefix):
                    target = ppu_dir / Path(name).name
                    target.write_bytes(zf.read(info))
                if name.startswith(acc_prefix) and not name.endswith(MOONEYE_EXCLUDED_SUFFIXES):
                    rel = name.removeprefix(acc_prefix)
                    target = acc_dir / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(info))


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)

    for rom in CPU_INSTRS:
        path = f"cpu_instrs/individual/{rom}.gb"
        _download(f"{BASE}/{path}", DEST / Path(path).name.replace("%20", "_"), path)

    _download(
        f"{BASE}/cpu_instrs/cpu_instrs.gb", DEST / "cpu_instrs.gb", "cpu_instrs/cpu_instrs.gb"
    )
    _download(
        f"{BASE}/instr_timing/instr_timing.gb",
        DEST / "instr_timing.gb",
        "instr_timing/instr_timing.gb",
    )
    _download(
        "https://github.com/mattcurrie/dmg-acid2/releases/download/v1.0/dmg-acid2.gb",
        DEST / "dmg-acid2.gb",
        "dmg-acid2",
    )
    _download(
        "https://github.com/mattcurrie/cgb-acid2/releases/download/v1.1/cgb-acid2.gbc",
        DEST / "cgb-acid2.gbc",
        "cgb-acid2",
    )

    for rom in DMG_SOUND:
        _download(
            f"{BASE}/dmg_sound/rom_singles/{rom}.gb",
            DEST / "dmg_sound" / f"{rom.replace('%20', '_')}.gb",
            f"dmg_sound/{rom}",
        )
    for rom in CGB_SOUND:
        _download(
            f"{BASE}/cgb_sound/rom_singles/{rom}.gb",
            DEST / "cgb_sound" / f"{rom.replace('%20', '_')}.gb",
            f"cgb_sound/{rom}",
        )

    for path in TIMING_PATHS:
        _download(f"{BASE}/{path}", DEST / "timing" / path.replace("/", "_"), path)

    _download(
        f"{BASE}/interrupt_time/interrupt_time.gb",
        DEST / "timing" / "interrupt_time.gb",
        "interrupt_time",
    )

    _fetch_mooneye()
    count = sum(1 for p in DEST.iterdir())
    print(f"done: {count} entries in {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
