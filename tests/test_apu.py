from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from gbjit import GameBoy, build_rom
from gbjit.audio import record
from gbjit.state import AUDIO_CAP, AUDIO_RATE

SPIN = b"\x18\xfe"


def poke(reg: int, value: int) -> bytes:
    """ld a,value ; ldh (reg),a"""
    return bytes([0x3E, value, 0xE0, reg & 0xFF])


def program(*writes: tuple[int, int]) -> GameBoy:
    code = b"".join(poke(r, v) for r, v in writes) + SPIN
    return GameBoy(build_rom(code))


def pulse(
    freq: int,
    *,
    duty: int = 0x80,
    env: int = 0xF0,
    before: Sequence[tuple[int, int]] = (),
    extra: Sequence[tuple[int, int]] = (),
) -> GameBoy:
    return program(
        (0x26, 0x80), (0x24, 0x77), (0x25, 0xFF), *before,
        (0x11, duty), (0x12, env), (0x13, freq & 0xFF), (0x14, 0x80 | (freq >> 8)),
        *extra,
    )  # fmt: skip


def peak_hz(samples: np.ndarray, channel: int = 0) -> float:
    mono = samples[:, channel].astype(float)
    mono -= mono.mean()
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    return float(np.fft.rfftfreq(len(mono), 1 / AUDIO_RATE)[spectrum.argmax()])


def rms(samples: np.ndarray, channel: int = 0) -> float:
    return float(np.sqrt(np.mean(samples[:, channel].astype(float) ** 2)))


def status(gb: GameBoy) -> int:
    return gb.read(0xFF26)


def test_pulse_channel_plays_the_programmed_pitch() -> None:
    samples = record(pulse(1750), 30)  # 131072 / (2048 - 1750) = 439.8 Hz
    assert abs(peak_hz(samples) - 440) < 6
    assert rms(samples) > 500


def test_pitch_follows_the_frequency_register() -> None:
    low = peak_hz(record(pulse(1500), 30))  # 238.9 Hz
    high = peak_hz(record(pulse(1900), 30))  # 885.4 Hz
    assert abs(low - 239) < 6 and abs(high - 885) < 10


def test_wave_channel_plays_a_sine_table() -> None:
    table = [int(7.5 + 7.5 * np.sin(2 * np.pi * i / 32)) for i in range(32)]
    wave_ram = [(table[i] << 4) | table[i + 1] for i in range(0, 32, 2)]
    writes = [(0x26, 0x80), (0x24, 0x77), (0x25, 0xFF), (0x1A, 0x00)]
    writes += [(0x30 + i, b) for i, b in enumerate(wave_ram)]
    writes += [(0x1A, 0x80), (0x1C, 0x20), (0x1D, 1750 & 0xFF), (0x1E, 0x80 | (1750 >> 8))]
    samples = record(program(*writes), 30)  # 65536 / 298 = 219.9 Hz
    assert abs(peak_hz(samples) - 220) < 5
    assert rms(samples) > 500


def test_noise_channel_is_broadband() -> None:
    gb = program((0x26, 0x80), (0x24, 0x77), (0x25, 0xFF), (0x21, 0xF0), (0x22, 0x33), (0x23, 0x80))
    samples = record(gb, 30)
    assert rms(samples) > 300
    mono = samples[:, 0].astype(float)
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    assert spectrum.max() < 0.2 * spectrum.sum()  # no single dominant tone


def test_envelope_decays_to_silence() -> None:
    samples = record(pulse(1750, env=0xF1), 60)  # volume 15 -> 0, one step per 1/64 s
    early = rms(samples[:2000])
    late = rms(samples[-8000:])
    assert early > 500 and late < early * 0.1


def test_envelope_can_rise() -> None:
    samples = record(pulse(1750, env=0x09), 60)  # volume 0 -> 15
    assert rms(samples[-8000:]) > 2.5 * rms(samples[1500:3500])


def test_length_counter_silences_the_channel() -> None:
    gb = pulse(1750, duty=0x80 | 0x3F, extra=[(0x14, 0xC0 | (1750 >> 8))])  # length 1, enabled
    gb.run_frames(5)
    assert not status(gb) & 1
    plain = pulse(1750)
    plain.run_frames(5)
    assert status(plain) & 1  # without length enable it keeps playing


def test_dac_off_disables_the_channel() -> None:
    gb = pulse(1750, extra=[(0x12, 0x00)])
    gb.run_frames(2)
    assert not status(gb) & 1


def test_sweep_raises_pitch_then_overflows() -> None:
    gb = pulse(1000, before=[(0x10, 0x11)])  # sweep period 1, shift 1, increasing
    gb.run_frames(1)
    first = int(gb.mem[0xFF13]) | ((int(gb.mem[0xFF14]) & 7) << 8)
    gb.run_frames(30)
    assert first > 1000
    assert not status(gb) & 1  # frequency overflowed past 2047 and the channel stopped


def test_panning_routes_channels() -> None:
    right_only = record(pulse(1750, extra=[(0x25, 0x01)]), 20)
    settled = slice(3000, None)  # skip the instructions before NR51 is rewritten
    assert rms(right_only[settled], 0) < 1 and rms(right_only[settled], 1) > 300
    left_only = record(pulse(1750, extra=[(0x25, 0x10)]), 20)
    assert rms(left_only[settled], 1) < 1 and rms(left_only[settled], 0) > 300


def test_master_volume_scales_output() -> None:
    loud = rms(record(pulse(1750, extra=[(0x24, 0x77)]), 20))
    quiet = rms(record(pulse(1750, extra=[(0x24, 0x11)]), 20))
    assert quiet < loud * 0.4


def test_power_off_silences_and_clears_registers() -> None:
    gb = pulse(1750, extra=[(0x26, 0x00)])
    samples = record(gb, 10)
    assert rms(samples[2000:]) == 0
    assert status(gb) == 0x70
    assert gb.read(0xFF12) == 0 and gb.read(0xFF24) == 0
    gb.write(0xFF12, 0xF0)  # writes are ignored while powered off
    assert gb.read(0xFF12) == 0


def test_register_read_masks() -> None:
    gb = GameBoy(build_rom(SPIN))
    for addr, expected in {
        0xFF10: 0x80, 0xFF11: 0x3F, 0xFF12: 0x00, 0xFF13: 0xFF, 0xFF14: 0xBF,
        0xFF1A: 0x7F, 0xFF1C: 0x9F, 0xFF20: 0xFF, 0xFF23: 0xBF,
    }.items():  # fmt: skip
        gb.write(addr, 0x00)
        assert gb.read(addr) == expected, hex(addr)
    gb.write(0xFF14, 0xFF)
    assert gb.read(0xFF14) == 0xFF


def test_wave_ram_is_readable_and_writable() -> None:
    gb = GameBoy(build_rom(SPIN))
    gb.write(0xFF30, 0xAB)
    gb.write(0xFF3F, 0xCD)
    assert gb.read(0xFF30) == 0xAB and gb.read(0xFF3F) == 0xCD


def test_sample_rate_matches_emulated_time() -> None:
    gb = GameBoy(build_rom(SPIN))
    gb.drain_audio()
    start = gb.cycles
    total = len(record(gb, 600))  # ten seconds of emulated time
    expected = (gb.cycles - start) / 4194304 * AUDIO_RATE
    assert abs(total - expected) < 3


def test_drain_overflow_keeps_the_newest_samples() -> None:
    gb = GameBoy(build_rom(SPIN))
    gb.drain_audio()
    gb.run_frames(30)  # far more than the ring buffer holds
    assert len(gb.drain_audio()) == AUDIO_CAP
    assert len(gb.drain_audio()) == 0


def test_audio_is_deterministic_across_save_state() -> None:
    gb = pulse(1750, env=0xF3)
    gb.run_frames(5)
    blob = gb.save_state()
    first = record(gb, 20)
    gb.load_state(blob)
    assert np.array_equal(record(gb, 20), first)


def test_silence_has_no_dc_offset() -> None:
    samples = record(GameBoy(build_rom(SPIN)), 60)
    assert np.abs(samples[-2000:]).max() < 50


@pytest.mark.parametrize("duty", [0x00, 0x40, 0x80, 0xC0])
def test_all_duty_cycles_keep_the_fundamental(duty: int) -> None:
    samples = record(pulse(1750, duty=duty), 30)[3000:]
    x = samples[:, 0].astype(float)
    x -= x.mean()
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1 / AUDIO_RATE)
    near_440 = spectrum[np.abs(freqs - 440) < 12].max()
    assert near_440 > 0.8 * spectrum.max()  # 12.5% pulses have a strong 2nd harmonic
