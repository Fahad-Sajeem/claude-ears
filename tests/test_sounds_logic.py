"""Fast tests for sounds and music logic (no AI models; uses the AudioSet label list)."""

from __future__ import annotations

import numpy as np
import pytest

from audio_ears import music
from audio_ears import sounds as snd
from audio_ears.report import sounds_lines, transcript_lines

from .synth import song

SR = 44100


def probs_with(n: int, **spans) -> np.ndarray:
    """Fake tagger output: label → list of (first_window, last_window, prob)."""
    names = snd.labels()
    p = np.full((n, len(names)), 0.01)
    for label, items in spans.items():
        for a, b, v in items:
            p[a:b + 1, names.index(label.replace("_", " "))] = v
    return p


# ---------------------------------------------------------------- label groups


def test_categories():
    cat = snd.categories()
    assert cat["Laughter"] == "human" and cat["Applause"] == "human"
    assert cat["Piano"] == "instrument" and cat["Percussion"] == "ignore"
    assert cat["Sad music"] == "mood" and cat["Pop music"] == "music_style"
    assert cat["Speech"] == "ignore" and cat["Music"] == "ignore"
    assert cat["Doorbell"] == "sound"


# ---------------------------------------------------------------- events and music


def test_events_are_merged_into_spans():
    # windows every 0.5 s; laughter strong in windows 10–14, then again at 16–17 (merged)
    p = probs_with(40, Laughter=[(10, 14, 0.6), (16, 17, 0.4)], Doorbell=[(30, 30, 0.5)])
    ev = snd.find_events(p, duration=21.0)
    laugh = [e for e in ev if e["sound"] == "Laughter"]
    assert len(laugh) == 1
    assert laugh[0]["start"] == pytest.approx(5.75) and laugh[0]["end"] == pytest.approx(9.75)
    assert laugh[0]["confidence"] == 0.6
    assert any(e["sound"] == "Doorbell" for e in ev)


def test_weak_sounds_are_ignored():
    p = probs_with(20, Laughter=[(3, 6, 0.2)])
    assert snd.find_events(p, duration=11.0) == []


def test_music_regions_merge_small_gaps_and_drop_blips():
    p = probs_with(60, Music=[(0, 10, 0.8), (13, 20, 0.7), (40, 41, 0.9)])
    regions = snd.music_regions(p, duration=31.0)
    assert len(regions) == 1  # 0–10 and 13–20 merged; 40–41 too short
    assert regions[0]["start"] == pytest.approx(0.75)


def test_region_tags_pick_mood_and_instruments():
    p = probs_with(20, Piano=[(0, 19, 0.5)], Sad_music=[(0, 19, 0.3)], Pop_music=[(0, 19, 0.2)])
    tags = snd.region_tags(p, 0, 11)
    assert tags["instruments"][0]["tag"] == "Piano"
    assert tags["moods"][0]["tag"] == "Sad"
    assert tags["styles"][0]["tag"] == "Pop"


def test_speech_music_overlap():
    speech = [{"start": 0, "end": 10}, {"start": 20, "end": 30}]
    assert snd.speech_music_overlap(speech, [{"start": 5, "end": 25}]) == 0.5
    assert snd.speech_music_overlap([], [{"start": 0, "end": 5}]) == 0.0


# ---------------------------------------------------------------- music analysis


@pytest.mark.parametrize("chords, bpm, key", [
    (("C", "G", "Am", "F"), 120, "C major"),
    (("Am", "Dm", "E", "Am"), 90, "A minor"),
])
def test_key_and_tempo(chords, bpm, key):
    y = song(chords=chords, bpm=bpm)
    assert music.estimate_key(y, SR)["key"] == key
    assert music.estimate_tempo(y, SR) == pytest.approx(bpm, abs=3)


def test_tempo_needs_enough_audio():
    assert music.estimate_tempo(song(bars=1), SR) is None


def test_mood_words_from_tags_then_rules():
    tags = {"moods": [{"tag": "Sad", "score": 0.3}]}
    assert music.mood_words(tags, {}, 120, -20) == ["sad"]
    major = {"mode": "major", "confidence": 0.8}
    assert music.mood_words({"moods": []}, major, 125, -20) == ["upbeat"]
    minor = {"mode": "minor", "confidence": 0.8}
    assert music.mood_words({"moods": []}, minor, 70, -20) == ["melancholic"]


def test_voice_music_balance_finds_loud_music():
    t = np.arange(10 * SR) / SR
    voice = 0.3 * np.sin(2 * np.pi * 200 * t)
    music_track = np.where(t < 5, 0.01, 0.25) * np.sin(2 * np.pi * 440 * t)  # loud after 5 s
    b = music.voice_music_balance(voice, music_track, SR, [{"start": 0, "end": 10}])
    assert b["checked_seconds"] == 10
    assert b["problems"] and b["problems"][0]["start"] == 5.0
    assert b["problems"][0]["severity"] == "covers the voice"


def test_noise_level():
    sr = 16000
    rng = np.random.default_rng(0)
    t = np.arange(10 * sr) / sr
    audio = 0.001 * rng.normal(size=len(t))
    audio[: 5 * sr] += 0.3 * np.sin(2 * np.pi * 200 * t[: 5 * sr])
    n = music.noise_level(audio, sr, [{"start": 0, "end": 5}], [])
    assert n["snr_db"] > 40 and n["verdict"] == "very clean"
    assert music.noise_level(audio, sr, [{"start": 0, "end": 10}], [])["snr_db"] is None


# ---------------------------------------------------------------- report


def _sounds():
    return {"music": [{"start": 0.0, "end": 8.0, "mood": ["upbeat"], "key": "C major", "tempo_bpm": 120.0,
                       "pace": "fast", "instruments": ["Piano"], "styles": [], "energy": "steady",
                       "under_speech": True}],
            "music_time": 8.0, "speech_music_overlap": 0.5, "use_clean_voice": True,
            "events": [{"sound": "Laughter", "kind": "human", "start": 4.0, "end": 5.0, "confidence": 0.7}],
            "balance": {"median_gap_db": 15.0, "problems": []},
            "noise": {"snr_db": 30.0, "verdict": "clean"}}


def test_sounds_summary():
    text = "\n".join(sounds_lines(_sounds()))
    assert "0:00–0:08 · upbeat · C major · 120 BPM (fast) · piano · under speech" in text
    assert "well balanced" in text
    assert "laughter (0:04)" in text


def test_markers_appear_in_the_transcript():
    a = {"sentences": [{"start": 1.0, "end": 3.0, "speaker": "A", "text": "Hello there."},
                       {"start": 5.5, "end": 7.0, "speaker": "A", "text": "That was funny."}],
         "pauses": [], "sounds": _sounds()}
    lines = transcript_lines(a)
    assert lines[0].startswith("   ♪ music starts: upbeat")
    assert any("[laughter 0:04–0:05]" in l for l in lines)
    assert lines.index(next(l for l in lines if "laughter" in l)) < lines.index(
        next(l for l in lines if "That was funny" in l))
    assert lines[-1] == "   ♪ music ends"
