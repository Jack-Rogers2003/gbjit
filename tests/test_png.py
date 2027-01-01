from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest

from gbjit.png import encode_png


def decode(png: bytes) -> np.ndarray:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, size = 8, b"", (0, 0)
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        tag, body = png[pos + 4 : pos + 8], png[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", png[pos + 8 + length : pos + 12 + length])
        assert crc == zlib.crc32(tag + body) & 0xFFFFFFFF
        if tag == b"IHDR":
            size = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat += body
        pos += 12 + length
    w, h = size
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(h, 1 + w * 3)
    assert (raw[:, 0] == 0).all()
    return raw[:, 1:].reshape(h, w, 3)


def test_roundtrip() -> None:
    img = np.random.default_rng(0).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    assert (decode(encode_png(img)) == img).all()


def test_scaling() -> None:
    img = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    out = decode(encode_png(img, scale=3))
    assert out.shape == (6, 6, 3) and (out[:3, :3] == img[0, 0]).all()


def test_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="H, W, 3"):
        encode_png(np.zeros((4, 4), dtype=np.uint8))
