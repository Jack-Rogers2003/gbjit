"""Audio processing unit: two pulse channels (one with sweep), a wave channel
and a noise channel, a 512 Hz frame sequencer, mixing and panning.

How it stays cheap
------------------
* Lazy: the APU does nothing per instruction beyond adding to a counter. The
  pending cycles are processed in batches of roughly one output sample, or
  immediately before any access to an audio register (so register reads and
  writes still see the correct time).
* Anti-aliased by construction: instead of point-sampling each channel, the
  level is *integrated* over every cycle of an output sample (a box filter).
  Square waves at high pitch therefore do not alias into noise.
* Integer arithmetic only, writing straight into a ring buffer that lives in
  the main memory array; Python drains it between frames.

Not modelled: the quirks of reading or writing wave RAM while the wave channel
is playing, and the frequency-timer phase delay after a trigger.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._jit import i64, jit, jit_inline
from .state import (
    APU_ACC,
    APU_ACC_N,
    APU_HP_L,
    APU_HP_R,
    APU_PENDING,
    APU_POWER,
    APU_SAMPLE_ACC,
    APU_SEQ_CLK,
    APU_SEQ_STEP,
    APU_WRITE,
    AUDIO_BASE,
    AUDIO_CAP,
    AUDIO_RATE,
    CGB,
    CH1,
    CH2,
    CH3,
    CH4,
    CPU_HZ,
    N_ENV,
    N_LEN,
    N_LFSR,
    N_ON,
    N_TIMER,
    N_VOL,
    SQ_ENV,
    SQ_LEN,
    SQ_NEG_USED,
    SQ_ON,
    SQ_POS,
    SQ_SHADOW,
    SQ_SWEEP_EN,
    SQ_SWEEP_T,
    SQ_TIMER,
    SQ_VOL,
    W_LEN,
    W_ON,
    W_POS,
    W_TIMER,
)

SEQ_PERIOD = 8192  # cycles per frame-sequencer step (512 Hz)

DUTY = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 1],  # 12.5%
        [1, 0, 0, 0, 0, 0, 0, 1],  # 25%
        [1, 0, 0, 0, 0, 1, 1, 1],  # 50%
        [0, 1, 1, 1, 1, 1, 1, 0],  # 75%
    ],
    dtype=np.uint8,
).ravel()
NOISE_DIVISOR = np.array([8, 16, 32, 48, 64, 80, 96, 112], dtype=np.int64)

# Bits that read back as 1 for NR10..NR52 and the unused registers up to $FF2F.
READ_MASK = np.array(
    [0x80, 0x3F, 0x00, 0xFF, 0xBF, 0xFF, 0x3F, 0x00, 0xFF, 0xBF, 0x7F, 0xFF, 0x9F, 0xFF, 0xBF, 0xFF]
    + [0xFF, 0x00, 0x00, 0xBF, 0x00, 0x00, 0x70] + [0xFF] * 9,
    dtype=np.uint8,
)  # fmt: skip


# ----------------------------------------------------------------- ring buffer
@jit
def _ring_write(m: NDArray[np.uint8], s: NDArray[np.int64], left: int, right: int) -> None:
    idx = int(s[APU_WRITE]) % AUDIO_CAP
    o = AUDIO_BASE + idx * 4
    m[o] = left & 0xFF
    m[o + 1] = (left >> 8) & 0xFF
    m[o + 2] = right & 0xFF
    m[o + 3] = (right >> 8) & 0xFF
    s[APU_WRITE] += 1


# --------------------------------------------------------------- channel logic
@jit
def _sq_freq(m: NDArray[np.uint8], nr1: int) -> int:
    return i64(m[nr1 + 2]) | ((i64(m[nr1 + 3]) & 7) << 8)


@jit
def _sq_run(m: NDArray[np.uint8], s: NDArray[np.int64], b: int, nr1: int, step: int) -> int:
    """Advance a pulse channel by ``step`` cycles; returns level x cycles."""
    if not s[b + SQ_ON]:
        return 0
    duty = i64(m[nr1]) >> 6
    period = (2048 - _sq_freq(m, nr1)) * 4
    vol = int(s[b + SQ_VOL])
    timer = int(s[b + SQ_TIMER])
    pos = int(s[b + SQ_POS])
    total = 0
    t = step
    while t > 0:
        run = t if t < timer else timer
        if DUTY[duty * 8 + pos]:
            total += vol * run
        timer -= run
        t -= run
        if timer == 0:
            timer = period
            pos = (pos + 1) & 7
    s[b + SQ_TIMER] = timer
    s[b + SQ_POS] = pos
    return total


@jit
def _wave_run(m: NDArray[np.uint8], s: NDArray[np.int64], step: int) -> int:
    if not s[CH3 + W_ON]:
        return 0
    period = (2048 - (i64(m[0xFF1D]) | ((i64(m[0xFF1E]) & 7) << 8))) * 2
    code = (i64(m[0xFF1C]) >> 5) & 3
    shift = 4 if code == 0 else code - 1
    timer = int(s[CH3 + W_TIMER])
    pos = int(s[CH3 + W_POS])
    total = 0
    t = step
    while t > 0:
        run = t if t < timer else timer
        byte = i64(m[0xFF30 + (pos >> 1)])
        nibble = (byte >> 4) if (pos & 1) == 0 else (byte & 0x0F)
        total += (nibble >> shift) * run
        timer -= run
        t -= run
        if timer == 0:
            timer = period
            pos = (pos + 1) & 31
    s[CH3 + W_TIMER] = timer
    s[CH3 + W_POS] = pos
    return total


@jit
def _noise_run(m: NDArray[np.uint8], s: NDArray[np.int64], step: int) -> int:
    if not s[CH4 + N_ON]:
        return 0
    nr43 = i64(m[0xFF22])
    period = int(NOISE_DIVISOR[nr43 & 7]) << (nr43 >> 4)
    vol = int(s[CH4 + N_VOL])
    timer = int(s[CH4 + N_TIMER])
    lfsr = int(s[CH4 + N_LFSR])
    total = 0
    t = step
    while t > 0:
        run = t if t < timer else timer
        if (lfsr & 1) == 0:
            total += vol * run
        timer -= run
        t -= run
        if timer == 0:
            timer = period
            bit = (lfsr & 1) ^ ((lfsr >> 1) & 1)
            lfsr = (lfsr >> 1) | (bit << 14)
            if nr43 & 8:  # 7-bit mode
                lfsr = (lfsr & ~0x40) | (bit << 6)
    s[CH4 + N_TIMER] = timer
    s[CH4 + N_LFSR] = lfsr
    return total


# ------------------------------------------------------- frame sequencer pieces
@jit
def _sweep_calc(m: NDArray[np.uint8], s: NDArray[np.int64]) -> int:
    shadow = int(s[CH1 + SQ_SHADOW])
    nr10 = i64(m[0xFF10])
    delta = shadow >> (nr10 & 7)
    if nr10 & 8:
        new = shadow - delta
        s[CH1 + SQ_NEG_USED] = 1
    else:
        new = shadow + delta
    if new > 2047:
        s[CH1 + SQ_ON] = 0
    return new


@jit
def _sweep_tick(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    t = int(s[CH1 + SQ_SWEEP_T]) - 1
    s[CH1 + SQ_SWEEP_T] = t
    if t > 0:
        return
    nr10 = i64(m[0xFF10])
    period = (nr10 >> 4) & 7
    s[CH1 + SQ_SWEEP_T] = period if period else 8
    if s[CH1 + SQ_SWEEP_EN] and period > 0:
        new = _sweep_calc(m, s)
        if new <= 2047 and (nr10 & 7) > 0:
            s[CH1 + SQ_SHADOW] = new
            m[0xFF13] = new & 0xFF
            m[0xFF14] = (i64(m[0xFF14]) & 0xF8) | (new >> 8)
            _sweep_calc(m, s)  # second overflow check


@jit
def _env_tick(
    m: NDArray[np.uint8], s: NDArray[np.int64], on_i: int, vol_i: int, env_i: int, nr2: int
) -> None:
    if not s[on_i]:
        return
    reg = i64(m[nr2])
    period = reg & 7
    if period == 0:
        return
    t = int(s[env_i]) - 1
    s[env_i] = t
    if t <= 0:
        s[env_i] = period
        vol = int(s[vol_i])
        if reg & 8:
            if vol < 15:
                vol += 1
        elif vol > 0:
            vol -= 1
        s[vol_i] = vol


@jit
def _len_tick(m: NDArray[np.uint8], s: NDArray[np.int64], nr4: int, on_i: int, len_i: int) -> None:
    if (i64(m[nr4]) & 0x40) and s[len_i] > 0:
        s[len_i] -= 1
        if s[len_i] == 0:
            s[on_i] = 0


@jit
def _seq_tick(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    step = int(s[APU_SEQ_STEP])
    if (step & 1) == 0:
        _len_tick(m, s, 0xFF14, CH1 + SQ_ON, CH1 + SQ_LEN)
        _len_tick(m, s, 0xFF19, CH2 + SQ_ON, CH2 + SQ_LEN)
        _len_tick(m, s, 0xFF1E, CH3 + W_ON, CH3 + W_LEN)
        _len_tick(m, s, 0xFF23, CH4 + N_ON, CH4 + N_LEN)
    if step == 2 or step == 6:
        _sweep_tick(m, s)
    if step == 7:
        _env_tick(m, s, CH1 + SQ_ON, CH1 + SQ_VOL, CH1 + SQ_ENV, 0xFF12)
        _env_tick(m, s, CH2 + SQ_ON, CH2 + SQ_VOL, CH2 + SQ_ENV, 0xFF17)
        _env_tick(m, s, CH4 + N_ON, CH4 + N_VOL, CH4 + N_ENV, 0xFF21)
    s[APU_SEQ_STEP] = (step + 1) & 7


# --------------------------------------------------------------------- mixing
@jit
def _emit_sample(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    n = int(s[APU_ACC_N])
    if n == 0:
        n = 1
    nr51 = i64(m[0xFF25])
    nr50 = i64(m[0xFF24])
    left = 0
    right = 0
    for ch in range(4):
        if ch == 0:
            dac = i64(m[0xFF12]) & 0xF8
        elif ch == 1:
            dac = i64(m[0xFF17]) & 0xF8
        elif ch == 2:
            dac = i64(m[0xFF1A]) & 0x80
        else:
            dac = i64(m[0xFF21]) & 0xF8
        level = (int(s[APU_ACC + ch]) * 256) // n - 1920  # Q8, centred on zero
        s[APU_ACC + ch] = 0
        if dac == 0:
            continue
        if nr51 & (0x10 << ch):
            left += level
        if nr51 & (1 << ch):
            right += level
    s[APU_ACC_N] = 0
    lv = ((nr50 >> 4) & 7) + 1
    rv = (nr50 & 7) + 1
    lin = (left * lv * 17) >> 6
    rin = (right * rv * 17) >> 6
    # One-pole high-pass: the real output stage blocks DC the same way. The
    # capacitor state is kept in Q8 so it can decay all the way to zero.
    lq = lin << 8
    lout_q = lq - int(s[APU_HP_L])
    s[APU_HP_L] = lq - ((lout_q * 65270) >> 16)
    rq = rin << 8
    rout_q = rq - int(s[APU_HP_R])
    s[APU_HP_R] = rq - ((rout_q * 65270) >> 16)
    lout = lout_q >> 8
    rout = rout_q >> 8
    lout = max(-32768, min(32767, lout))
    rout = max(-32768, min(32767, rout))
    _ring_write(m, s, lout, rout)


@jit
def apu_advance(m: NDArray[np.uint8], s: NDArray[np.int64], n: int) -> None:
    if not s[APU_POWER]:
        acc = int(s[APU_SAMPLE_ACC]) + n * AUDIO_RATE
        count = acc // CPU_HZ
        s[APU_SAMPLE_ACC] = acc - count * CPU_HZ
        s[APU_HP_L] = 0
        s[APU_HP_R] = 0
        for _ in range(count):
            _ring_write(m, s, 0, 0)
        return
    while n > 0:
        acc = int(s[APU_SAMPLE_ACC])
        to_sample = (CPU_HZ - acc + AUDIO_RATE - 1) // AUDIO_RATE
        to_seq = SEQ_PERIOD - int(s[APU_SEQ_CLK])
        step = n
        if to_sample < step:
            step = to_sample
        if to_seq < step:
            step = to_seq
        s[APU_ACC] += _sq_run(m, s, CH1, 0xFF11, step)
        s[APU_ACC + 1] += _sq_run(m, s, CH2, 0xFF16, step)
        s[APU_ACC + 2] += _wave_run(m, s, step)
        s[APU_ACC + 3] += _noise_run(m, s, step)
        s[APU_ACC_N] += step
        s[APU_SEQ_CLK] += step
        if s[APU_SEQ_CLK] >= SEQ_PERIOD:
            s[APU_SEQ_CLK] = 0
            _seq_tick(m, s)
        acc += step * AUDIO_RATE
        if acc >= CPU_HZ:
            acc -= CPU_HZ
            _emit_sample(m, s)
        s[APU_SAMPLE_ACC] = acc
        n -= step


@jit
def apu_sync(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    """Process every cycle the APU has not seen yet."""
    pending = int(s[APU_PENDING])
    if pending > 0:
        s[APU_PENDING] = 0
        apu_advance(m, s, pending)


@jit_inline
def apu_step(m: NDArray[np.uint8], s: NDArray[np.int64], cycles: int) -> None:
    """Per-instruction fast path: one add, one compare."""
    pending = s[APU_PENDING] + cycles
    s[APU_PENDING] = pending
    if pending >= 96:
        apu_sync(m, s)


# ------------------------------------------------------------ register access
WAVE_WINDOW = 2  # CPU access works when the channel's next fetch is this close
WAVE_TRIGGER_DELAY = 7  # extra cycles before the first fetch after a trigger (DMG)
WAVE_CORRUPT_WINDOW = 2  # a retrigger this soon after a fetch corrupts wave RAM (DMG)


@jit
def _wave_period(m: NDArray[np.uint8]) -> int:
    return (2048 - (i64(m[0xFF1D]) | ((i64(m[0xFF1E]) & 7) << 8))) * 2


@jit
def _wave_corrupt(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    """Retriggering channel 3 right around a sample fetch corrupts wave RAM on
    the original hardware: the 4-byte block being read overwrites the first
    bytes (just the first byte when the position is in the first block)."""
    offset = ((int(s[CH3 + W_POS]) + 1) >> 1) & 0xF
    if offset < 4:
        m[0xFF30] = m[0xFF30 + offset]
    else:
        base = offset & ~3
        for i in range(4):
            m[0xFF30 + i] = m[0xFF30 + base + i]


@jit
def _wave_reachable(m: NDArray[np.uint8], s: NDArray[np.int64]) -> int:
    """While channel 3 plays, DMG only exposes the byte about to be fetched
    inside ``WAVE_WINDOW``; CGB always exposes the currently playing byte."""
    if s[CGB]:
        return (int(s[CH3 + W_POS]) >> 1) & 0xF
    if int(s[CH3 + W_TIMER]) <= WAVE_WINDOW:
        return ((int(s[CH3 + W_POS]) + 1) & 31) >> 1
    return -1


@jit
def wave_ram_write(m: NDArray[np.uint8], s: NDArray[np.int64], a: int, v: int) -> None:
    apu_sync(m, s)
    if s[CH3 + W_ON]:
        idx = _wave_reachable(m, s)
        if idx >= 0:
            m[0xFF30 + idx] = v
    else:
        m[a] = v


@jit
def apu_read(m: NDArray[np.uint8], s: NDArray[np.int64], a: int) -> int:
    apu_sync(m, s)
    if a >= 0xFF30:
        if s[CH3 + W_ON]:
            idx = _wave_reachable(m, s)
            return 0xFF if idx < 0 else i64(m[0xFF30 + idx])
        return i64(m[a])
    if a == 0xFF26:
        status = 0x70
        if s[APU_POWER]:
            status |= 0x80
        if s[CH1 + SQ_ON]:
            status |= 1
        if s[CH2 + SQ_ON]:
            status |= 2
        if s[CH3 + W_ON]:
            status |= 4
        if s[CH4 + N_ON]:
            status |= 8
        return status
    return i64(m[a]) | int(READ_MASK[a - 0xFF10])


@jit
def _length_write(
    s: NDArray[np.int64], on_i: int, len_i: int, maxlen: int, was_enabled: bool, v: int
) -> bool:
    """Shared NRx4 behaviour. Returns True when the write triggers the channel."""
    enabled = (v & 0x40) != 0
    odd_phase = (int(s[APU_SEQ_STEP]) & 1) == 1  # next step does not clock length
    if (not was_enabled) and enabled and s[len_i] > 0 and odd_phase:
        s[len_i] -= 1  # enabling length mid-phase gives one extra clock
        if s[len_i] == 0 and not (v & 0x80):
            s[on_i] = 0
    if v & 0x80:
        if s[len_i] == 0:
            s[len_i] = maxlen - 1 if (enabled and odd_phase) else maxlen
        return True
    return False


@jit
def _sq_trigger(m: NDArray[np.uint8], s: NDArray[np.int64], b: int, nr1: int) -> None:
    nr2 = i64(m[nr1 + 1])
    s[b + SQ_ON] = 1 if (nr2 & 0xF8) else 0
    s[b + SQ_TIMER] = (2048 - _sq_freq(m, nr1)) * 4
    s[b + SQ_VOL] = nr2 >> 4
    period = nr2 & 7
    s[b + SQ_ENV] = period if period else 8


@jit
def _ch1_sweep_trigger(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    nr10 = i64(m[0xFF10])
    period = (nr10 >> 4) & 7
    shift = nr10 & 7
    s[CH1 + SQ_SHADOW] = _sq_freq(m, 0xFF11)
    s[CH1 + SQ_NEG_USED] = 0
    s[CH1 + SQ_SWEEP_T] = period if period else 8
    s[CH1 + SQ_SWEEP_EN] = 1 if (period > 0 or shift > 0) else 0
    if shift > 0:
        _sweep_calc(m, s)


@jit
def _power_off(m: NDArray[np.uint8], s: NDArray[np.int64]) -> None:
    for a in range(0xFF10, 0xFF26):
        m[a] = 0
    s[CH1 + SQ_ON] = 0
    s[CH2 + SQ_ON] = 0
    s[CH3 + W_ON] = 0
    s[CH4 + N_ON] = 0
    s[CH1 + SQ_VOL] = 0
    s[CH2 + SQ_VOL] = 0
    s[CH4 + N_VOL] = 0
    if s[CGB]:
        s[CH1 + SQ_LEN] = 0
        s[CH2 + SQ_LEN] = 0
        s[CH3 + W_LEN] = 0
        s[CH4 + N_LEN] = 0
    s[APU_POWER] = 0


@jit
def apu_write(m: NDArray[np.uint8], s: NDArray[np.int64], a: int, v: int) -> None:
    apu_sync(m, s)
    if a == 0xFF26:
        if (v & 0x80) and not s[APU_POWER]:
            s[APU_POWER] = 1
            s[APU_SEQ_STEP] = 0
            s[APU_SEQ_CLK] = 0
            s[CH1 + SQ_POS] = 0
            s[CH2 + SQ_POS] = 0
        elif not (v & 0x80) and s[APU_POWER]:
            _power_off(m, s)
        return
    if not s[APU_POWER]:
        if s[CGB]:
            return
        # On the original hardware only the length counters stay writable.
        if a == 0xFF11:
            s[CH1 + SQ_LEN] = 64 - (v & 63)
        elif a == 0xFF16:
            s[CH2 + SQ_LEN] = 64 - (v & 63)
        elif a == 0xFF1B:
            s[CH3 + W_LEN] = 256 - v
        elif a == 0xFF20:
            s[CH4 + N_LEN] = 64 - (v & 63)
        return
    if a == 0xFF10:
        # Leaving negate mode after a negated calculation disables the channel.
        if (int(m[a]) & 8) and not (v & 8) and s[CH1 + SQ_NEG_USED]:
            s[CH1 + SQ_ON] = 0
        m[a] = v
    elif a == 0xFF11 or a == 0xFF16:
        m[a] = v
        s[(CH1 if a == 0xFF11 else CH2) + SQ_LEN] = 64 - (v & 63)
    elif a == 0xFF12 or a == 0xFF17:
        m[a] = v
        if (v & 0xF8) == 0:
            s[(CH1 if a == 0xFF12 else CH2) + SQ_ON] = 0
    elif a == 0xFF14:
        was = (i64(m[a]) & 0x40) != 0
        m[a] = v & 0x47
        if _length_write(s, CH1 + SQ_ON, CH1 + SQ_LEN, 64, was, v):
            _sq_trigger(m, s, CH1, 0xFF11)
            _ch1_sweep_trigger(m, s)
    elif a == 0xFF19:
        was = (i64(m[a]) & 0x40) != 0
        m[a] = v & 0x47
        if _length_write(s, CH2 + SQ_ON, CH2 + SQ_LEN, 64, was, v):
            _sq_trigger(m, s, CH2, 0xFF16)
    elif a == 0xFF1A:
        m[a] = v
        if not (v & 0x80):
            s[CH3 + W_ON] = 0
    elif a == 0xFF1B:
        m[a] = v
        s[CH3 + W_LEN] = 256 - v
    elif a == 0xFF1E:
        was = (i64(m[a]) & 0x40) != 0
        m[a] = v & 0x47
        if _length_write(s, CH3 + W_ON, CH3 + W_LEN, 256, was, v):
            since_fetch = _wave_period(m) - int(s[CH3 + W_TIMER])
            if (not s[CGB]) and s[CH3 + W_ON] and 0 <= since_fetch < WAVE_CORRUPT_WINDOW:
                _wave_corrupt(m, s)
            s[CH3 + W_ON] = 1 if (i64(m[0xFF1A]) & 0x80) else 0
            freq = i64(m[0xFF1D]) | ((i64(m[0xFF1E]) & 7) << 8)
            delay = 6 if s[CGB] else WAVE_TRIGGER_DELAY
            s[CH3 + W_TIMER] = (2048 - freq) * 2 + delay
            s[CH3 + W_POS] = 0
    elif a == 0xFF20:
        m[a] = v
        s[CH4 + N_LEN] = 64 - (v & 63)
    elif a == 0xFF21:
        m[a] = v
        if (v & 0xF8) == 0:
            s[CH4 + N_ON] = 0
    elif a == 0xFF23:
        was = (i64(m[a]) & 0x40) != 0
        m[a] = v & 0x40
        if _length_write(s, CH4 + N_ON, CH4 + N_LEN, 64, was, v):
            nr42 = i64(m[0xFF21])
            s[CH4 + N_ON] = 1 if (nr42 & 0xF8) else 0
            nr43 = i64(m[0xFF22])
            s[CH4 + N_TIMER] = int(NOISE_DIVISOR[nr43 & 7]) << (nr43 >> 4)
            s[CH4 + N_LFSR] = 0x7FFF
            s[CH4 + N_VOL] = nr42 >> 4
            period = nr42 & 7
            s[CH4 + N_ENV] = period if period else 8
    elif a < 0xFF27:
        m[a] = v  # NR10, NR13, NR18, NR1C, NR1D, NR22, NR24, NR50, NR51, ...
