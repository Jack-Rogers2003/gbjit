from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gbjit import build_rom
from gbjit.audio import encode_wav
from gbjit.cli import main
from gbjit.service.app import Settings, create_app

SPIN = b"\x18\xfe"


def tone_rom() -> bytes:
    def poke(reg: int, val: int) -> bytes:
        return bytes([0x3E, val, 0xE0, reg])

    code = poke(0x26, 0x80) + poke(0x24, 0x77) + poke(0x25, 0xFF) + poke(0x11, 0x80)
    code += poke(0x12, 0xF0) + poke(0x13, 1750 & 0xFF) + poke(0x14, 0x80 | (1750 >> 8)) + SPIN
    return build_rom(code, title="TONE")


def test_wav_encoding_roundtrip() -> None:
    samples = (np.arange(200, dtype=np.int16) * 100).reshape(100, 2)
    with wave.open(io.BytesIO(encode_wav(samples))) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (
            2,
            2,
            44100,
            100,
        )
        assert np.array_equal(
            np.frombuffer(w.readframes(100), dtype="<i2").reshape(100, 2), samples
        )


def test_wav_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="n, 2"):
        encode_wav(np.zeros(10, dtype=np.int16))


def test_record_command_writes_a_wav(tmp_path: Path) -> None:
    rom, out = tmp_path / "tone.gb", tmp_path / "tone.wav"
    rom.write_bytes(tone_rom())
    assert main(["record", str(rom), "-o", str(out), "--frames", "30"]) == 0
    with wave.open(str(out)) as w:
        assert abs(w.getnframes() - 30 * 738) < 60


def test_audio_endpoint(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, max_frames=100))
    with TestClient(app) as client:
        rom_id = client.post("/roms", content=tone_rom()).json()["id"]
        resp = client.get(f"/roms/{rom_id}/audio.wav", params={"frames": 20})
        assert resp.status_code == 200 and resp.headers["content-type"] == "audio/wav"
        with wave.open(io.BytesIO(resp.content)) as w:
            assert abs(w.getnframes() - 20 * 738) < 60
        assert client.get(f"/roms/{rom_id}/audio.wav", params={"frames": 101}).status_code == 422
        assert client.get("/roms/missing/audio.wav").status_code == 404
