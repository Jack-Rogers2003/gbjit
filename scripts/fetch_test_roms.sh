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
# dmg-acid2 and cgb-acid2 (PPU accuracy) are published as release assets.
if [[ ! -s "$DEST/dmg-acid2.gb" ]]; then
  echo "fetching dmg-acid2"
  curl -fsSL "https://github.com/mattcurrie/dmg-acid2/releases/download/v1.0/dmg-acid2.gb" \
    -o "$DEST/dmg-acid2.gb"
fi
if [[ ! -s "$DEST/cgb-acid2.gbc" ]]; then
  echo "fetching cgb-acid2"
  curl -fsSL "https://github.com/mattcurrie/cgb-acid2/releases/download/v1.1/cgb-acid2.gbc" \
    -o "$DEST/cgb-acid2.gbc"
fi
# Sound accuracy ROMs go in their own folder (their file names overlap cpu_instrs).
mkdir -p "$DEST/dmg_sound" "$DEST/cgb_sound"
for rom in 01-registers 02-len%20ctr 03-trigger 04-sweep 05-sweep%20details \
  06-overflow%20on%20trigger 07-len%20sweep%20period%20sync 08-len%20ctr%20during%20power \
  09-wave%20read%20while%20on 10-wave%20trigger%20while%20on 11-regs%20after%20power \
  12-wave%20write%20while%20on; do
  out="$DEST/dmg_sound/$(echo "$rom" | sed 's/%20/_/g').gb"
  if [[ ! -s "$out" ]]; then
    echo "fetching dmg_sound/$rom"
    curl -fsSL "$BASE/dmg_sound/rom_singles/$rom.gb" -o "$out"
  fi
done
for rom in 01-registers 02-len%20ctr 03-trigger 04-sweep 05-sweep%20details \
  06-overflow%20on%20trigger 07-len%20sweep%20period%20sync 08-len%20ctr%20during%20power \
  09-wave%20read%20while%20on 10-wave%20trigger%20while%20on 11-regs%20after%20power \
  12-wave; do
  out="$DEST/cgb_sound/$(echo "$rom" | sed 's/%20/_/g').gb"
  if [[ ! -s "$out" ]]; then
    echo "fetching cgb_sound/$rom"
    curl -fsSL "$BASE/cgb_sound/rom_singles/$rom.gb" -o "$out"
  fi
done
# Memory-access timing ROMs (mem_timing reports over serial, mem_timing-2 on screen).
mkdir -p "$DEST/timing"
for path in mem_timing/individual/01-read_timing.gb mem_timing/individual/02-write_timing.gb \
  mem_timing/individual/03-modify_timing.gb mem_timing/mem_timing.gb \
  mem_timing-2/rom_singles/01-read_timing.gb mem_timing-2/rom_singles/02-write_timing.gb \
  mem_timing-2/rom_singles/03-modify_timing.gb; do
  out="$DEST/timing/$(echo "$path" | sed 's#/#_#g')"
  if [[ ! -s "$out" ]]; then
    echo "fetching $path"
    curl -fsSL "$BASE/$path" -o "$out"
  fi
done
# interrupt_time is CGB-only: it checks interrupt dispatch time at both CPU speeds.
if [[ ! -s "$DEST/timing/interrupt_time.gb" ]]; then
  echo "fetching interrupt_time"
  curl -fsSL "$BASE/interrupt_time/interrupt_time.gb" -o "$DEST/timing/interrupt_time.gb"
fi
# Mooneye acceptance suite (DMG-ABC / generic tests; excludes hardware-revision-specific ROMs).
mkdir -p "$DEST/mooneye/ppu" "$DEST/mooneye/acceptance"
if ! ls "$DEST/mooneye/ppu"/*.gb >/dev/null 2>&1 || ! ls "$DEST/mooneye/acceptance"/*.gb >/dev/null 2>&1; then
  echo "fetching Mooneye ROMs"
  zip_tmp="$(mktemp)"
  curl -fsSL "https://github.com/c-sp/game-boy-test-roms/releases/download/v7.0/game-boy-test-roms-v7.0.zip" -o "$zip_tmp"
  unzip -j -o -q "$zip_tmp" 'mooneye-test-suite/acceptance/ppu/*.gb' -d "$DEST/mooneye/ppu"
  (
    cd "$DEST/mooneye/acceptance"
    unzip -o -q "$zip_tmp" 'mooneye-test-suite/acceptance/*.gb' \
      -x 'mooneye-test-suite/acceptance/*-dmg0.gb' \
         'mooneye-test-suite/acceptance/*-mgb.gb' \
         'mooneye-test-suite/acceptance/*-sgb.gb' \
         'mooneye-test-suite/acceptance/*-sgb2.gb' \
         'mooneye-test-suite/acceptance/*-S.gb'
    mv mooneye-test-suite/acceptance/* .
    rm -rf mooneye-test-suite
  )
  rm -f "$zip_tmp"
fi
echo "done: $(ls "$DEST" | wc -l) ROMs in $DEST"
