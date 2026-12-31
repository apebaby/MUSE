#!/usr/bin/env python3
"""Original festive underscore for the 2027 New Year greeting film."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 44100
DURATION = 28.0


def env_adsr(n: int, a=0.01, d=0.12, s=0.55, r=0.25) -> np.ndarray:
    t = np.linspace(0, 1, n, endpoint=False)
    attack = max(1, int(a * n))
    decay = max(1, int(d * n))
    release = max(1, int(r * n))
    sustain_n = max(0, n - attack - decay - release)
    parts = [
        np.linspace(0, 1, attack, endpoint=False),
        np.linspace(1, s, decay, endpoint=False),
        np.full(sustain_n, s),
        np.linspace(s, 0, release),
    ]
    e = np.concatenate(parts)
    if len(e) < n:
        e = np.pad(e, (0, n - len(e)))
    return e[:n]


def karplus(freq: float, dur: float, decay: float = 0.996, brightness: float = 0.55) -> np.ndarray:
    n = int(SR * dur)
    period = max(2, int(SR / freq))
    buf = np.random.uniform(-1.0, 1.0, period)
    # soften the excitation so plucks feel more like silk strings
    kernel = np.array([0.25, 0.5, 0.25])
    buf = np.convolve(buf, kernel, mode="same")
    out = np.empty(n, dtype=np.float64)
    idx = 0
    prev = 0.0
    for i in range(n):
        cur = buf[idx]
        out[i] = cur
        nxt = buf[(idx + 1) % period]
        avg = decay * (brightness * cur + (1.0 - brightness) * 0.5 * (cur + nxt))
        buf[idx] = 0.5 * (avg + prev)
        prev = avg
        idx = (idx + 1) % period
    # gentle fade
    fade = min(n, int(0.04 * SR))
    out[-fade:] *= np.linspace(1, 0, fade)
    return out


def sine_tone(freq: float, dur: float, amp: float = 0.2) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    return amp * np.sin(2 * np.pi * freq * t) * env_adsr(n, 0.02, 0.2, 0.6, 0.35)


def temple_bell(freq: float, dur: float = 3.2) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    partials = [
        (1.00, 1.00, 1.8),
        (2.01, 0.45, 1.4),
        (2.74, 0.28, 1.1),
        (3.76, 0.16, 0.8),
        (5.12, 0.10, 0.55),
    ]
    sig = np.zeros(n)
    for ratio, amp, decay in partials:
        sig += amp * np.sin(2 * np.pi * freq * ratio * t) * np.exp(-decay * t)
    attack = int(0.004 * SR)
    sig[:attack] *= np.linspace(0, 1, attack)
    return sig


def taiko(dur: float = 0.55) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    freq = 78 * np.exp(-3.8 * t) + 36
    body = np.sin(2 * np.pi * np.cumsum(freq) / SR)
    noise = np.random.uniform(-1, 1, n) * np.exp(-18 * t)
    sig = 0.85 * body * np.exp(-4.6 * t) + 0.18 * noise
    return sig


def woodblock() -> np.ndarray:
    n = int(SR * 0.12)
    t = np.arange(n) / SR
    sig = np.sin(2 * np.pi * 980 * t) * np.exp(-42 * t)
    sig += 0.4 * np.sin(2 * np.pi * 1460 * t) * np.exp(-55 * t)
    return sig


def reverb(sig: np.ndarray, decay: float = 1.6, mix: float = 0.28) -> np.ndarray:
    n_ir = int(SR * decay)
    t = np.arange(n_ir) / SR
    rng = np.random.default_rng(7)
    ir = rng.normal(0, 1, n_ir) * np.exp(-3.2 * t)
    ir[: int(0.01 * SR)] *= np.linspace(0, 1, int(0.01 * SR))
    wet = np.convolve(sig, ir, mode="full")[: len(sig)]
    wet /= np.max(np.abs(wet)) + 1e-9
    dry_peak = np.max(np.abs(sig)) + 1e-9
    return (1 - mix) * sig + mix * wet * dry_peak


def place(dst: np.ndarray, src: np.ndarray, start: float, gain: float = 1.0) -> None:
    i = int(start * SR)
    if i >= len(dst):
        return
    j = min(len(dst), i + len(src))
    dst[i:j] += gain * src[: j - i]


def pentatonic_hz() -> dict[str, float]:
    # D gong-inspired pentatonic, warm and festive
    names = ["D3", "E3", "G3", "A3", "B3", "D4", "E4", "G4", "A4", "B4", "D5", "E5", "G5", "A5"]
    base = {
        "D3": 146.83,
        "E3": 164.81,
        "G3": 196.00,
        "A3": 220.00,
        "B3": 246.94,
        "D4": 293.66,
        "E4": 329.63,
        "G4": 392.00,
        "A4": 440.00,
        "B4": 493.88,
        "D5": 587.33,
        "E5": 659.25,
        "G5": 783.99,
        "A5": 880.00,
    }
    return {k: base[k] for k in names}


def compose(path: Path) -> None:
    n = int(SR * DURATION)
    mix = np.zeros(n, dtype=np.float64)
    notes = pentatonic_hz()
    rng = np.random.default_rng(2027)

    # warm drone
    t = np.arange(n) / SR
    drone = 0.045 * np.sin(2 * np.pi * notes["D3"] * t)
    drone += 0.028 * np.sin(2 * np.pi * notes["A3"] * t)
    drone += 0.018 * np.sin(2 * np.pi * notes["D4"] * t * 0.5)
    swell = np.clip((t - 0.2) / 2.4, 0, 1) * np.clip((DURATION - 0.6 - t) / 1.4, 0, 1)
    mix += drone * swell

    # opening bells
    place(mix, temple_bell(notes["D4"], 4.0), 0.35, 0.22)
    place(mix, temple_bell(notes["A4"], 3.4), 3.15, 0.16)
    place(mix, temple_bell(notes["D5"], 3.6), 5.05, 0.18)

    # guzheng-like figures
    melody = [
        (5.2, "D4", 1.4),
        (5.7, "E4", 1.2),
        (6.2, "G4", 1.3),
        (6.8, "A4", 1.5),
        (7.5, "D5", 1.6),
        (8.3, "A4", 1.2),
        (8.9, "G4", 1.2),
        (9.5, "E4", 1.3),
        (10.2, "G4", 1.2),
        (10.8, "A4", 1.3),
        (11.4, "D5", 1.5),
        (12.1, "E5", 1.3),
        (12.8, "D5", 1.4),
        (13.5, "A4", 1.2),
        (14.1, "G4", 1.2),
        (14.7, "E4", 1.3),
        (15.4, "G4", 1.2),
        (16.0, "A4", 1.3),
        (16.6, "B4", 1.2),
        (17.2, "D5", 1.5),
        (17.9, "E5", 1.3),
        (18.6, "D5", 1.4),
        (19.3, "A4", 1.2),
        (19.9, "G4", 1.2),
        (20.5, "E5", 1.4),
        (21.2, "D5", 1.6),
        (22.0, "A4", 1.3),
        (22.6, "D5", 1.5),
        (23.3, "E5", 1.4),
        (24.0, "G5", 1.6),
        (24.8, "A5", 1.8),
        (25.6, "D5", 1.8),
        (26.4, "A4", 1.6),
    ]
    for start, name, dur in melody:
        pluck = karplus(notes[name], dur, decay=0.9965, brightness=0.52)
        place(mix, pluck, start, 0.20)

    # lower ostinato
    ost = ["D3", "A3", "D3", "G3", "D3", "A3", "E3", "A3"]
    t0 = 5.15
    step = 0.72
    i = 0
    while t0 < 26.4:
        pluck = karplus(notes[ost[i % len(ost)]], 1.5, decay=0.9972, brightness=0.42)
        place(mix, pluck, t0, 0.13)
        t0 += step
        i += 1

    # blessing accents
    for hit_t in (8.05, 10.85, 13.65, 16.45, 19.25):
        place(mix, woodblock(), hit_t, 0.16)
        place(mix, temple_bell(notes["A4"], 2.2), hit_t, 0.08)

    # taiko under reveal and finale
    for hit_t, g in ((5.15, 0.28), (7.55, 0.18), (21.70, 0.32), (22.55, 0.22), (24.75, 0.30)):
        place(mix, taiko(), hit_t, g)

    place(mix, temple_bell(notes["D5"], 4.2), 21.75, 0.20)
    place(mix, temple_bell(notes["A4"], 3.8), 24.80, 0.18)
    place(mix, temple_bell(notes["D4"], 3.4), 25.10, 0.14)

    # sparkle highs
    sparkle_times = np.linspace(6.0, 25.5, 18)
    highs = ["D5", "E5", "G5", "A5"]
    for i, st in enumerate(sparkle_times):
        name = highs[i % len(highs)]
        pluck = karplus(notes[name] * 1.002, 0.9, decay=0.994, brightness=0.62)
        place(mix, pluck, float(st + rng.uniform(-0.04, 0.04)), 0.045)

    mix = reverb(mix, decay=1.8, mix=0.30)

    # master fades and limiter
    fade_in = int(0.25 * SR)
    fade_out = int(1.15 * SR)
    mix[:fade_in] *= np.linspace(0, 1, fade_in)
    mix[-fade_out:] *= np.linspace(1, 0, fade_out)
    peak = np.max(np.abs(mix)) + 1e-9
    mix = mix / peak * 0.89

    pcm = np.clip(mix * 32767, -32767, 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"wrote {path}  peak={peak:.3f}  seconds={DURATION}")


if __name__ == "__main__":
    compose(Path("/tmp/nywork/score.wav"))
