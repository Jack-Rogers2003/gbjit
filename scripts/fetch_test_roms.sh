#!/usr/bin/env bash
# Download freely distributable community test ROMs into tests/roms/.
# They are not committed to the repository.
set -euo pipefail

DEST="$(cd "$(dirname "$0")/.." && pwd)/tests/roms"
BASE="https://raw.githubusercontent.com/retrio/gb-test-roms/master"
mkdir -p "$DEST"

fetch() {
  local path="$1" out="$DEST/$(basename "$1" | sed "s/%20/_/g")"
  if [[ -s "$out" ]]; then return; fi
  echo "fetching $path"
  curl -fsSL "$BASE/$path" -o "$out"
}

for rom in \
  01-special 02-interrupts 03-op%20sp,hl 04-op%20r,imm 05-op%20rp 06-ld%20r,r \
  07-jr,jp,call,ret,rst 08-misc%20instrs 09-op%20r,r 10-bit%20ops 11-op%20a,\(hl\); do
  fetch "cpu_instrs/individual/${rom}.gb"
done
fetch "cpu_instrs/cpu_instrs.gb"
fetch "instr_timing/instr_timing.gb"
# dmg-acid2 (PPU accuracy) is published as a release asset.
if [[ ! -s "$DEST/dmg-acid2.gb" ]]; then
  echo "fetching dmg-acid2"
  curl -fsSL "https://github.com/mattcurrie/dmg-acid2/releases/download/v1.0/dmg-acid2.gb" \
    -o "$DEST/dmg-acid2.gb"
fi
echo "done: $(ls "$DEST" | wc -l) ROMs in $DEST"
