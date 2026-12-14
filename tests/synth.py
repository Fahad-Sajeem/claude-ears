"""A tiny synthesizer for test music with a known key and tempo (no files needed)."""

from __future__ import annotations

import numpy as np

NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
CHORDS = {  # root, third, fifth (semitones above C4 = MIDI 60)
    "C": (0, 4, 7), "G": (7, 11, 14), "Am": (9, 12, 16), "F": (5, 9, 12),
    "Dm": (2, 5, 9), "E": (4, 8, 11),
}


def _hz(semitone_from_c4: float) -> float:
    return 261.63 * 2 ** (semitone_from_c4 / 12)


def _piano(freq: float, dur: float, sr: int) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    env = np.exp(-3.0 * t) * (1 - np.exp(-200 * t))
    tone = sum(np.sin(2 * np.pi * freq * k * t) / k ** 1.5 for k in range(1, 7))
    return env * tone


def song(chords=("C", "G", "Am", "F"), bpm: float = 120, bars: int = 8, sr: int = 44100,
         drums: bool = True, seed: int = 0) -> np.ndarray:
    """Piano chords (one per bar, 4 beats), bass notes, kick on 1 & 3, hi-hat on every 8th."""
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    total = int(bars * 4 * beat * sr) + sr
    out = np.zeros(total)
    for bar in range(bars):
        name = chords[bar % len(chords)]
        start = int(bar * 4 * beat * sr)
        for b in range(4):  # chord struck on every beat
            pos = start + int(b * beat * sr)
            for st in CHORDS[name]:
                note = _piano(_hz(st), beat * 1.5, sr) * 0.18
                out[pos:pos + len(note)] += note[: total - pos]
        bass = _piano(_hz(CHORDS[name][0] - 24), 4 * beat, sr) * 0.35
        out[start:start + len(bass)] += bass[: total - start]
        if drums:
            for b in range(4):
                pos = start + int(b * beat * sr)
                if b in (0, 2):
                    t = np.arange(int(0.25 * sr)) / sr
                    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-30 * t)) * t) * np.exp(-12 * t) * 0.6
                    out[pos:pos + len(kick)] += kick[: total - pos]
                for half in (0, 1):
                    p = pos + int(half * beat / 2 * sr)
                    hat = rng.normal(size=int(0.04 * sr)) * np.exp(-np.arange(int(0.04 * sr)) / (0.008 * sr)) * 0.08
                    out[p:p + len(hat)] += hat[: total - p]
    out /= np.max(np.abs(out)) + 1e-9
    return (out * 0.8).astype(np.float32)


VOWELS = {  # formant centres and widths (Hz) of sung vowels
    "a": [(800, 110), (1200, 120), (2500, 200)], "e": [(500, 90), (1800, 150), (2600, 200)],
    "i": [(300, 70), (2300, 150), (3000, 200)], "o": [(500, 90), (850, 100), (2500, 200)],
    "u": [(330, 70), (800, 100), (2300, 200)],
}


def _formant_filter(x: np.ndarray, sr: int, formants) -> np.ndarray:
    from scipy.signal import lfilter

    out = np.zeros_like(x)
    for fc, bw in formants:  # two-pole resonators in parallel
        r = np.exp(-np.pi * bw / sr)
        a = [1, -2 * r * np.cos(2 * np.pi * fc / sr), r * r]
        out += lfilter([1 - r], a, x)
    return out


def sung(notes, sr: int = 44100, total: float | None = None, vibrato: float = 0.3,
         vibrato_hz: float = 5.5, robotic: bool = False, seed: int = 1) -> np.ndarray:
    """A voice-like singer (so voice/music separation keeps it as a voice): a glottal
    pulse train through vowel formants, breath noise, consonant bursts at note starts,
    natural vibrato and small cycle-to-cycle wobble. notes: [(midi, start_s, dur_s, cents_off)]."""
    rng = np.random.default_rng(seed)
    end = max(s + d for _, s, d, _ in notes) + 0.5
    out = np.zeros(int((total or end) * sr))
    vowels = list(VOWELS)
    for k, (midi, start, dur, cents) in enumerate(notes):
        n = int(dur * sr)
        t = np.arange(n) / sr
        semis = np.full(n, midi + cents / 100.0)
        if not robotic:
            ramp = np.minimum(1, t / 0.15)  # vibrato grows after the attack, like a singer
            semis = semis + vibrato * ramp * np.sin(2 * np.pi * vibrato_hz * t + rng.uniform(0, 6))
            semis = semis + np.cumsum(rng.normal(0, 0.0001, n))  # slow drift (a few cents)
            semis = semis + np.convolve(rng.normal(0, 0.03, n), np.ones(200) / 200, mode="same")  # jitter
        f = 440 * 2 ** ((semis - 69) / 12)
        phase = np.cumsum(f) / sr
        frac = phase % 1.0
        source = (frac < 0.4) * np.sin(np.pi * frac / 0.4) ** 2  # glottal pulses
        source = np.diff(source, prepend=0) * 30
        shimmer = 1 + np.convolve(rng.normal(0, 0.08, n), np.ones(300) / 300, mode="same")
        breath = rng.normal(0, 0.04, n)
        x = _formant_filter(source * shimmer + breath, sr, VOWELS[vowels[k % len(vowels)]])
        env = np.minimum(1, t / 0.04) * np.clip((dur - t) / 0.06, 0, 1)
        x = x * env
        s = int(start * sr)
        cons = int(0.04 * sr)  # a short "s"/"t"-like burst before the vowel
        if s - cons >= 0 and k % 2 == 0:
            burst = rng.normal(0, 1, cons) * np.hanning(cons)
            burst = np.diff(burst, prepend=0) * 0.6
            out[s - cons:s] += burst * np.max(np.abs(x)) * 0.5
        out[s:s + n] += x[: len(out) - s]
    out /= np.max(np.abs(out)) + 1e-9
    return (out * 0.7).astype(np.float32)
