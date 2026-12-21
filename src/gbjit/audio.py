"""Recording audio from a running machine and WAV encoding."""

from __future__ import annotations

import io
import wave

import numpy as np
from numpy.typing import NDArray

from .emulator import GameBoy
from .state import AUDIO_RATE


def record(gb: GameBoy, frames: int) -> NDArray[np.int16]:
    """Run ``frames`` frames and return all audio produced, as ``(n, 2)`` int16."""
    gb.drain_audio()  # discard anything buffered before the recording starts
    chunks = []
    for _ in range(frames):
        gb.run_frame()
        chunks.append(gb.drain_audio())
    return np.concatenate(chunks) if chunks else np.zeros((0, 2), dtype=np.int16)


def encode_wav(samples: NDArray[np.int16], rate: int = AUDIO_RATE) -> bytes:
    """Encode ``(n, 2)`` int16 samples as a 16-bit stereo WAV file."""
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError("expected an (n, 2) array")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.ascontiguousarray(samples, dtype="<i2").tobytes())
    return buf.getvalue()
