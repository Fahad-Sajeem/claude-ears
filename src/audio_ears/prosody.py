"""Voice measurements, read straight from the sound: pitch, loudness, speed,
sentence endings and word emphasis.

Pitch uses librosa's pYIN tracker at 8 kHz with 20 ms steps (about 7x faster than
full rate, same result for speaking voices). All pitch differences are in
semitones, so men's and women's voices compare fairly.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np

from .media import SPEECH_SR

HOP = 0.02  # seconds per analysis frame
PITCH_SR = 8000
FMIN, FMAX = 65.0, 500.0

# Thresholds (semitones / dB) tuned for speech
RISE = 1.5  # ending pitch change that counts as rising/falling
MONOTONE = 2.5  # pitch range below this sounds flat
EXPRESSIVE = 7.0  # pitch range above this sounds lively


@dataclass
class Track:
    """Frame-level pitch (Hz, NaN when unvoiced) and loudness (dBFS), every 20 ms."""
    f0: np.ndarray
    db: np.ndarray

    def span(self, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(start / HOP), max(int(start / HOP) + 1, int(np.ceil(end / HOP)))
        return self.f0[a:b], self.db[a:b]


def track(audio: np.ndarray, sr: int = SPEECH_SR) -> Track:
    import librosa

    low = librosa.resample(audio, orig_sr=sr, target_sr=PITCH_SR, res_type="soxr_hq")
    f0, voiced, _ = librosa.pyin(low, fmin=FMIN, fmax=FMAX, sr=PITCH_SR, frame_length=512,
                                 hop_length=int(HOP * PITCH_SR), resolution=0.2)
    f0 = np.where(voiced, f0, np.nan)
    hop = int(HOP * sr)
    rms = librosa.feature.rms(y=audio, frame_length=2 * hop, hop_length=hop)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    n = min(len(f0), len(db))
    return Track(f0[:n], db[:n])


def semitones(hz: np.ndarray, ref: float) -> np.ndarray:
    return 12 * np.log2(hz / ref)


# --------------------------------------------------------------------------- syllables

_VOWELS = re.compile(r"[aeiouyáéíóúàèìòùäëïöüâêîôû]+", re.I)


class SyllableCounter:
    """pyphen hyphenation where the language is supported, vowel groups otherwise."""

    def __init__(self, language: str | None):
        self.dic = None
        try:
            import pyphen

            lang = {"en": "en_US"}.get(language or "", language or "")
            supported = pyphen.language_fallback(lang) if lang else None
            if supported:
                self.dic = pyphen.Pyphen(lang=supported)
        except Exception:
            self.dic = None

    def count(self, word: str) -> int:
        w = re.sub(r"[^\w']", "", word)
        if not w:
            return 0
        if w.isdigit():
            return max(1, len(w))  # rough: numbers are read digit by digit or longer
        if self.dic:
            # hyphenation undercounts some words; take the larger of the two estimates
            return max(len(self.dic.inserted(w).split("-")), self._vowel_groups(w))
        return self._vowel_groups(w)

    @staticmethod
    def _vowel_groups(w: str) -> int:
        n = len(_VOWELS.findall(w))
        if w.lower().endswith("e") and n > 1 and not w.lower().endswith(("le", "ee")):
            n -= 1  # silent final e: "make", "time"
        return max(1, n)


# --------------------------------------------------------------------------- per sentence


@dataclass
class SentenceProsody:
    pitch_hz: float | None  # median pitch
    pitch_range_st: float | None  # 10th–90th percentile range, semitones
    loudness_db: float  # median dBFS of the sentence
    syllables: int
    syl_per_sec: float  # speaking speed
    ending: str  # "rising" | "falling" | "level" | "unknown"
    ending_change_st: float | None
    emphasis: list[int] = field(default_factory=list)  # indexes of emphasized words
    voiced_ratio: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _ending(f0: np.ndarray) -> tuple[str, float | None]:
    """Compare the pitch of the last ~0.4 s of voicing with the part before it."""
    voiced = f0[~np.isnan(f0)]
    if len(voiced) < 15:
        return "unknown", None
    tail = voiced[-max(5, min(20, len(voiced) // 4)):]
    body = voiced[:-len(tail)]
    if len(body) < 5:
        return "unknown", None
    change = float(np.median(semitones(tail, np.median(body))))
    # within the tail, also look at its own direction (catches a final up-turn)
    half = len(tail) // 2
    turn = float(np.median(semitones(tail[half:], np.median(tail[:half])))) if half >= 3 else 0.0
    total = change + 0.5 * turn
    if total >= RISE:
        return "rising", round(total, 1)
    if total <= -RISE:
        return "falling", round(total, 1)
    return "level", round(total, 1)


def _emphasis(words: list[dict], tr: Track, counter: SyllableCounter) -> list[int]:
    """Words that stand out from their sentence: louder, higher and/or stretched."""
    if len(words) < 4:
        return []
    feats = []
    for w in words:
        f0, db = tr.span(w["start"], w["end"])
        v = f0[~np.isnan(f0)]
        syl = max(1, counter.count(w["word"]))
        feats.append([
            float(np.percentile(db, 90)) if len(db) else -80.0,
            float(np.median(v)) if len(v) else np.nan,
            (w["end"] - w["start"]) / syl,
        ])
    f = np.array(feats, dtype=float)
    # pitch in semitones vs the sentence's median, so it's comparable across voices
    if np.all(np.isnan(f[:, 1])):
        f[:, 1] = 0.0
    else:
        ref = np.nanmedian(f[:, 1])
        f[:, 1] = np.where(np.isnan(f[:, 1]), 0.0, semitones(np.nan_to_num(f[:, 1], nan=ref), ref))

    def z(col):
        sd = np.std(col)
        return (col - np.mean(col)) / sd if sd > 1e-6 else np.zeros_like(col)

    score = z(f[:, 0]) + z(f[:, 1]) + 0.5 * z(f[:, 2])
    # at most one emphasized word per 6 words, and it must clearly stand out
    k = max(1, len(words) // 6)
    best = [int(i) for i in np.argsort(-score)[:k] if score[i] >= 2.2]
    return sorted(best)


def measure(sentences: list[dict], tr: Track, language: str | None) -> list[SentenceProsody]:
    counter = SyllableCounter(language)
    out = []
    for s in sentences:
        f0, db = tr.span(s["start"], s["end"])
        voiced = f0[~np.isnan(f0)]
        syl = sum(counter.count(w["word"]) for w in s["words"])
        dur = max(0.2, s["end"] - s["start"])
        if len(voiced) >= 5:
            p10, p50, p90 = np.percentile(voiced, [10, 50, 90])
            pitch, prange = round(float(p50), 1), round(float(12 * np.log2(p90 / p10)), 1)
        else:
            pitch, prange = None, None
        ending, change = _ending(f0)
        active = db[db > np.max(db) - 30] if len(db) else db  # ignore gaps between words
        out.append(SentenceProsody(
            pitch_hz=pitch,
            pitch_range_st=prange,
            loudness_db=round(float(np.median(active)), 1) if len(active) else -80.0,
            syllables=syl,
            syl_per_sec=round(syl / dur, 2),
            ending=ending,
            ending_change_st=change,
            emphasis=_emphasis(s["words"], tr, counter),
            voiced_ratio=round(len(voiced) / max(1, len(f0)), 2),
        ))
    return out


def speaker_baselines(sentences: list[dict], pros: list[SentenceProsody]) -> dict[str, dict]:
    """Each speaker's normal pitch, loudness and speed (medians over their sentences)."""
    by: dict[str, list[SentenceProsody]] = {}
    for s, p in zip(sentences, pros):
        by.setdefault(s["speaker"], []).append(p)
    base = {}
    for spk, ps in by.items():
        pitches = [p.pitch_hz for p in ps if p.pitch_hz]
        ranges = [p.pitch_range_st for p in ps if p.pitch_range_st is not None]
        base[spk] = {
            "pitch_hz": round(float(np.median(pitches)), 1) if pitches else None,
            "pitch_range_st": round(float(np.median(ranges)), 1) if ranges else None,
            "loudness_db": round(float(np.median([p.loudness_db for p in ps])), 1),
            "syl_per_sec": round(float(np.median([p.syl_per_sec for p in ps])), 2),
            "sentences": len(ps),
        }
    return base
