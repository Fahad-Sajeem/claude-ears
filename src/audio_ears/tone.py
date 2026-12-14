"""Combine emotion scores and voice measurements into a tone for every sentence.

Energy (calm ↔ intense) and positivity (unpleasant ↔ pleasant) are estimated from
the emotion probabilities plus how the voice compares to that speaker's own normal.
A descriptive tone ("excited", "calm", "frustrated", …) is then chosen by simple,
readable rules. The words themselves are left to Claude, which can spot sarcasm
when the tone and the words disagree.
"""

from __future__ import annotations

import numpy as np

from .emotion import AROUSAL, VALENCE, expected
from .prosody import EXPRESSIVE, MONOTONE

# "Different from usual" thresholds
LOUDER_DB = 4.0
HIGHER_ST = 2.0
FASTER = 0.25  # ±25 % speed


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def level(x: float | None) -> str:
    if x is None:
        return "unknown"
    return "high" if x >= 0.66 else "low" if x < 0.4 else "medium"


def compare_to_usual(p: dict, base: dict) -> dict:
    """How this sentence differs from the speaker's own normal voice."""
    d = {"loudness_db": round(p["loudness_db"] - base["loudness_db"], 1),
         "speed_ratio": round(p["syl_per_sec"] / base["syl_per_sec"], 2) if base["syl_per_sec"] else None,
         "pitch_st": None}
    if p["pitch_hz"] and base["pitch_hz"]:
        d["pitch_st"] = round(float(12 * np.log2(p["pitch_hz"] / base["pitch_hz"])), 1)
    return d


def relative_notes(diff: dict) -> list[str]:
    notes = []
    if diff["loudness_db"] >= LOUDER_DB:
        notes.append("louder")
    elif diff["loudness_db"] <= -LOUDER_DB:
        notes.append("quieter")
    if diff["pitch_st"] is not None:
        if diff["pitch_st"] >= HIGHER_ST:
            notes.append("higher")
        elif diff["pitch_st"] <= -HIGHER_ST:
            notes.append("lower")
    if diff["speed_ratio"]:
        if diff["speed_ratio"] >= 1 + FASTER:
            notes.append("faster")
        elif diff["speed_ratio"] <= 1 - FASTER:
            notes.append("slower")
    return notes


def energy(probs: dict, p: dict, diff: dict) -> float | None:
    """0 = very calm, 1 = very intense: half from the emotion, half from the voice."""
    prior = expected(probs, AROUSAL)
    voice = 0.5
    voice += 0.04 * diff["loudness_db"]  # +4 dB → +0.16
    if diff["pitch_st"] is not None:
        voice += 0.04 * diff["pitch_st"]
    if diff["speed_ratio"]:
        voice += 0.4 * (diff["speed_ratio"] - 1)
    if p["pitch_range_st"] is not None:
        voice += 0.03 * (p["pitch_range_st"] - 5.0)  # lively pitch adds energy
    voice = _clip01(voice)
    return round(voice if prior is None else 0.5 * prior + 0.5 * voice, 2)


def describe(emo: str, conf: float, en: float | None, p: dict, notes: list[str]) -> str:
    """A plain-language tone from emotion + energy + voice (see README table)."""
    flat = p["pitch_range_st"] is not None and p["pitch_range_st"] < MONOTONE
    lively = p["pitch_range_st"] is not None and p["pitch_range_st"] > EXPRESSIVE
    e = level(en)
    if emo == "unclear" or conf < 0.35:
        return "mixed / unclear"
    if emo == "happy":
        return "excited" if e == "high" or (lively and "faster" in notes) else \
            "warm" if e == "low" else "cheerful"
    if emo == "angry":
        return "angry" if e == "high" or "louder" in notes else "frustrated"
    if emo == "sad":
        return "upset" if e != "low" else ("down" if not flat else "flat / tired")
    if emo == "fearful":
        return "anxious" if e == "high" or "faster" in notes else "nervous / unsure"
    if emo == "surprised":
        return "astonished" if e == "high" else "surprised"
    if emo == "disgusted":
        return "disgusted"
    # neutral
    if flat and e == "low":
        return "flat / bored"
    if e == "low":
        return "calm"
    if e == "high":
        return "animated"
    if p["ending"] == "falling" and not flat:
        return "confident"
    return "neutral"


def build(sentences: list[dict], emotions: list[dict], pros: list[dict], baselines: dict) -> list[dict]:
    """One tone record per sentence."""
    out = []
    for s, em, p in zip(sentences, emotions, pros):
        base = baselines[s["speaker"]]
        diff = compare_to_usual(p, base)
        notes = relative_notes(diff)
        en = energy(em["probs"], p, diff)
        pos = expected(em["probs"], VALENCE)
        flat = p["pitch_range_st"] is not None and p["pitch_range_st"] < MONOTONE
        lively = p["pitch_range_st"] is not None and p["pitch_range_st"] > EXPRESSIVE
        out.append({
            "emotion": em["label"],
            "emotion_score": em["score"],
            "emotion_reliable": em["reliable"],
            "emotion_windows": em["windows"],
            "probs": em["probs"],
            "tone": describe(em["label"], em["score"], en, p, notes),
            "energy": en,
            "positivity": pos,
            "pitch": "monotone" if flat else "expressive" if lively else "normal",
            "ending": p["ending"],
            "vs_usual": notes,
            "diff": diff,
            "emphasis": [s["words"][i]["word"] for i in p["emphasis"]],
            "emphasis_idx": p["emphasis"],
            "prosody": p,
        })
    return out


def speaker_profiles(sentences: list[dict], tones: list[dict], baselines: dict) -> list[dict]:
    """How each speaker generally sounds."""
    profiles = []
    for spk, base in baselines.items():
        idx = [i for i, s in enumerate(sentences) if s["speaker"] == spk]
        if not idx:
            continue
        weights = [sentences[i]["end"] - sentences[i]["start"] for i in idx]
        emo_time: dict[str, float] = {}
        for i, w in zip(idx, weights):
            emo_time[tones[i]["emotion"]] = emo_time.get(tones[i]["emotion"], 0.0) + w
        total = sum(weights) or 1.0
        top = sorted(emo_time.items(), key=lambda kv: -kv[1])[:3]
        energies = [tones[i]["energy"] for i in idx if tones[i]["energy"] is not None]
        positivity = [tones[i]["positivity"] for i in idx if tones[i]["positivity"] is not None]
        rng = base["pitch_range_st"]
        profiles.append({
            "speaker": spk,
            "main_emotions": [{"emotion": e, "share": round(100 * t / total)} for e, t in top],
            "energy": round(float(np.mean(energies)), 2) if energies else None,
            "positivity": round(float(np.mean(positivity)), 2) if positivity else None,
            "pitch_hz": base["pitch_hz"],
            "pitch_style": None if rng is None else "monotone" if rng < MONOTONE
            else "expressive" if rng > EXPRESSIVE else "normal",
            "speed_syl_per_sec": base["syl_per_sec"],
            "loudness_db": base["loudness_db"],
        })
    return profiles
