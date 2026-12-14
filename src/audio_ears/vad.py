"""Where is someone speaking? (Silero VAD)

Gives speech regions and the pauses between them. Runs on the CPU: it is tiny and
fast (about 1 s per 10 minutes of audio), which keeps the GPU free for Whisper.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from .media import SPEECH_SR

# Pause categories (seconds)
PAUSE_MIN = 0.5  # shorter gaps are normal breathing between words
LONG_PAUSE = 2.0
DEAD_AIR = 4.0
# A gap with no speech but loud sound (applause, laughter, music, a crowd) is not a pause:
# its level is close to the voice's and clearly above the recording's quiet floor.
SOUND_GAP_MIN = 2.0
SOUND_VS_SPEECH_DB = -10.0
SOUND_ABOVE_FLOOR_DB = 6.0


@dataclass
class Region:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)


@dataclass
class Pause:
    start: float
    end: float
    duration: float
    kind: str  # "pause" | "long" | "dead_air" | "sound" (no words, but loud sound)
    position: str = "middle"  # "start" | "middle" | "end" (leading/trailing silence)
    level_db: float | None = None  # gap level relative to the speech (0 = as loud as the voice)

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def _model():
    from silero_vad import load_silero_vad

    return load_silero_vad()


def speech_regions(
    audio: np.ndarray,
    sr: int = SPEECH_SR,
    threshold: float = 0.5,
    min_silence: float = 0.25,
    min_speech: float = 0.15,
) -> list[Region]:
    """Speech regions in 16 kHz mono audio, in seconds."""
    import torch
    from silero_vad import get_speech_timestamps

    if sr != SPEECH_SR:
        raise ValueError("speech_regions expects 16 kHz audio")
    if audio.size == 0:
        return []
    stamps = get_speech_timestamps(
        torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)),
        _model(),
        sampling_rate=sr,
        threshold=threshold,
        min_silence_duration_ms=int(min_silence * 1000),
        min_speech_duration_ms=int(min_speech * 1000),
        speech_pad_ms=30,
        return_seconds=False,
    )
    return [Region(round(s["start"] / sr, 3), round(s["end"] / sr, 3)) for s in stamps]


def _kind(duration: float) -> str:
    if duration >= DEAD_AIR:
        return "dead_air"
    if duration >= LONG_PAUSE:
        return "long"
    return "pause"


def find_pauses(regions: list[Region], total_duration: float) -> list[Pause]:
    """Gaps between speech regions that are long enough to notice (≥ 0.5 s)."""
    pauses: list[Pause] = []
    if not regions:
        if total_duration > 0:
            pauses.append(Pause(0.0, round(total_duration, 3), round(total_duration, 3),
                                _kind(total_duration), "start"))
        return pauses

    def add(start: float, end: float, position: str) -> None:
        d = round(end - start, 3)
        if d >= PAUSE_MIN:
            pauses.append(Pause(round(start, 3), round(end, 3), d, _kind(d), position))

    add(0.0, regions[0].start, "start")
    for a, b in zip(regions, regions[1:]):
        add(a.end, b.start, "middle")
    add(regions[-1].end, total_duration, "end")
    return pauses


def _frame_db(audio: np.ndarray, sr: int, frame: float = 0.1) -> np.ndarray:
    n = int(sr * frame)
    k = len(audio) // n
    if k == 0:
        return np.zeros(0)
    f = audio[: k * n].reshape(k, n).astype(np.float64)
    return 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-12)


def mark_sound_gaps(pauses: list[Pause], regions: list[Region], audio: np.ndarray,
                    sr: int = SPEECH_SR) -> list[Pause]:
    """Measure each gap's level against the voice. Gaps of 2 s+ that are nearly as loud
    as the speech become kind "sound": something else fills them (applause, music…)."""
    db = _frame_db(audio, sr)
    if not len(db) or not regions:
        return pauses
    t = (np.arange(len(db)) + 0.5) * 0.1
    in_speech = np.zeros(len(db), bool)
    for r in regions:
        in_speech |= (t >= r.start) & (t < r.end)
    if not in_speech.any():
        return pauses
    speech_db = float(np.median(db[in_speech]))
    floor_db = float(np.percentile(db, 5))
    for p in pauses:
        m = (t >= p.start) & (t < p.end)
        if m.sum() < 3:
            continue
        gap_db = float(np.percentile(db[m], 75))  # sustained level, not one loud moment
        p.level_db = round(gap_db - speech_db, 1)
        if (p.duration >= SOUND_GAP_MIN and gap_db - speech_db >= SOUND_VS_SPEECH_DB
                and gap_db - floor_db >= SOUND_ABOVE_FLOOR_DB):
            p.kind = "sound"
    return pauses
