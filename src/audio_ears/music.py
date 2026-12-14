"""Music mood (tempo, key, energy) and how loud music is compared with the voice."""

from __future__ import annotations

import numpy as np

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl–Kessler key profiles
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Voice-over-music guidance: broadcast mixes keep music well below speech.
BALANCE_OK = 12.0  # dB the voice should be above the music
BALANCE_BAD = 6.0


def _db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9))


def estimate_key(y: np.ndarray, sr: int) -> dict:
    """Best of 24 major/minor keys by correlating average chroma with key profiles."""
    import librosa

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=2048).mean(axis=1)
    if chroma.sum() <= 0:
        return {"key": None, "mode": None, "confidence": 0.0}
    scores = []
    for mode, prof in (("major", MAJOR), ("minor", MINOR)):
        for k in range(12):
            scores.append((float(np.corrcoef(chroma, np.roll(prof, k))[0, 1]), KEYS[k], mode))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    return {"key": f"{best[1]} {best[2]}", "mode": best[2], "confidence": round(best[0], 2),
            "margin": round(best[0] - second[0], 2)}


def estimate_tempo(y: np.ndarray, sr: int) -> float | None:
    import librosa

    if len(y) < sr * 6:  # too short for a stable beat
        return None
    onset = librosa.onset.onset_strength(y=y, sr=sr)
    if onset.max() <= 0:
        return None
    tempo = librosa.feature.tempo(onset_envelope=onset, sr=sr, aggregate=np.median)
    return round(float(np.atleast_1d(tempo)[0]), 0)


def energy_trend(y: np.ndarray, sr: int) -> str:
    """Compare the loudness of the first and last third."""
    n = len(y) // 3
    if n < sr:
        return "steady"
    diff = _db(y[-n:]) - _db(y[:n])
    return "rising" if diff >= 4 else "falling" if diff <= -4 else "steady"


def mood_words(tags: dict, key: dict, tempo: float | None, level_db: float) -> list[str]:
    """Plain words for the feel of the music, from tags first, then key/tempo rules."""
    words = []
    mood_map = {"Happy": "happy", "Funny": "playful", "Sad": "sad", "Tender": "gentle",
                "Exciting": "exciting", "Angry": "aggressive", "Scary": "tense / scary"}
    for m in tags.get("moods", []):
        if m["score"] >= 0.12:
            words.append(mood_map.get(m["tag"], m["tag"].lower()))
    if not words:
        fast = tempo is not None and tempo >= 115
        slow = tempo is not None and tempo < 85
        minor = key.get("mode") == "minor" and key.get("confidence", 0) >= 0.5
        major = key.get("mode") == "major" and key.get("confidence", 0) >= 0.5
        if minor and slow:
            words.append("melancholic")
        elif minor and fast:
            words.append("tense / driving")
        elif major and fast:
            words.append("upbeat")
        elif major:
            words.append("bright")
        elif minor:
            words.append("serious / dark")
        if slow and level_db < -30:
            words.append("calm")
    return words or ["neutral background"]


def describe_region(music: np.ndarray, sr: int, tags: dict, start: float, end: float) -> dict:
    """Mood record for one stretch of music (music-only audio, mono)."""
    y = music[int(start * sr):int(end * sr)]
    key = estimate_key(y, sr) if len(y) >= sr * 3 else {"key": None, "mode": None, "confidence": 0.0}
    tempo = estimate_tempo(y, sr)
    level = round(_db(y), 1)
    return {
        "start": start, "end": end, "tempo_bpm": tempo,
        "pace": None if tempo is None else "fast" if tempo >= 115 else "slow" if tempo < 85 else "medium",
        "key": key["key"] if key.get("confidence", 0) >= 0.5 else None,
        "key_confidence": key.get("confidence", 0.0),
        "loudness_db": level, "energy": energy_trend(y, sr),
        "instruments": [t["tag"] for t in tags["instruments"]],
        "styles": [t["tag"] for t in tags["styles"]],
        "mood": mood_words(tags, key, tempo, level),
    }


def voice_music_balance(voice: np.ndarray, music: np.ndarray, sr: int,
                        speech_regions: list[dict], step: float = 1.0,
                        music_regions: list[dict] | None = None) -> dict:
    """How far the voice sits above the music, second by second, while someone speaks.
    With music_regions, only seconds inside them count (separation leaves a little of the
    voice in the music track, which isn't music)."""
    diffs, times = [], []
    def in_music(t: float) -> bool:
        return music_regions is None or any(m["start"] - 0.5 <= t and t + step <= m["end"] + 0.5
                                            for m in music_regions)
    hop = int(step * sr)
    for r in speech_regions:
        for s in range(int(r["start"] * sr), int(r["end"] * sr) - hop + 1, hop):
            v, m = _db(voice[s:s + hop]), _db(music[s:s + hop])
            if m < -60 or not in_music(s / sr):  # no music in this second
                continue
            diffs.append(v - m)
            times.append(s / sr)
    if not diffs:
        return {"checked_seconds": 0, "median_gap_db": None, "problems": []}
    d = np.array(diffs)
    problems: list[dict] = []
    for t, g in zip(times, d):
        if g < BALANCE_OK:
            sev = "covers the voice" if g < BALANCE_BAD else "a bit loud"
            last = problems[-1] if problems else None
            if last and t - last["end"] <= step and last["severity"] == sev:
                last["end"] = round(t + step, 1)
                last["min_gap_db"] = round(min(last["min_gap_db"], float(g)), 1)
            else:
                problems.append({"start": round(t, 1), "end": round(t + step, 1),
                                 "min_gap_db": round(float(g), 1), "severity": sev})
    return {"checked_seconds": len(d), "median_gap_db": round(float(np.median(d)), 1),
            "problems": [p for p in problems if p["end"] - p["start"] >= 2 * step or p["severity"] == "covers the voice"]}


def noise_level(audio: np.ndarray, sr: int, speech_regions: list[dict], music: list[dict]) -> dict:
    """Rough signal-to-noise: speech loudness vs the quiet parts with no speech or music."""
    mask = np.zeros(len(audio), dtype=bool)
    for r in speech_regions:
        mask[int(r["start"] * sr):int(r["end"] * sr)] = True
    busy = mask.copy()
    for m in music:
        busy[int(m["start"] * sr):int(m["end"] * sr)] = True
    quiet = audio[~busy]
    if not mask.any() or len(quiet) < sr:  # need at least 1 s of background
        return {"snr_db": None, "verdict": "unknown (no quiet background to measure)"}
    # use the quieter half of background frames, so a door slam doesn't count as noise
    frames = quiet[: len(quiet) // 400 * 400].reshape(-1, 400)
    frame_db = 20 * np.log10(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-9)
    floor = float(np.median(np.sort(frame_db)[: max(1, len(frame_db) // 2)]))
    snr = _db(audio[mask]) - floor
    verdict = ("very clean" if snr >= 40 else "clean" if snr >= 25 else
               "some background noise" if snr >= 15 else "noisy")
    return {"snr_db": round(snr, 1), "verdict": verdict}
