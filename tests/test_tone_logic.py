"""Fast tests for tone logic and voice measurements (no AI models)."""

from __future__ import annotations

import numpy as np
import pytest

from audio_ears.emotion import AROUSAL, VALENCE, expected
from audio_ears.prosody import HOP, SyllableCounter, Track, _emphasis, _ending, measure
from audio_ears.report import marked_text, tone_line
from audio_ears.tone import compare_to_usual, describe, energy, relative_notes


def probs(**kw):
    base = {e: 0.0 for e in AROUSAL}
    base.update(kw)
    return base


# ---------------------------------------------------------------- emotion → numbers


def test_expected_positivity_and_energy():
    assert expected(probs(happy=1.0), VALENCE) > 0.8
    assert expected(probs(angry=1.0), VALENCE) < 0.2
    assert expected(probs(sad=1.0), AROUSAL) < expected(probs(angry=1.0), AROUSAL)
    assert expected(probs(), VALENCE) is None


# ---------------------------------------------------------------- compared to usual


BASE = {"pitch_hz": 100.0, "pitch_range_st": 5.0, "loudness_db": -20.0, "syl_per_sec": 4.0}


def sentence(**kw):
    p = {"pitch_hz": 100.0, "pitch_range_st": 5.0, "loudness_db": -20.0, "syl_per_sec": 4.0,
         "ending": "level"}
    p.update(kw)
    return p


@pytest.mark.parametrize("change, note", [
    (dict(loudness_db=-14.0), "louder"),
    (dict(loudness_db=-27.0), "quieter"),
    (dict(pitch_hz=126.0), "higher"),  # +4 semitones
    (dict(pitch_hz=80.0), "lower"),
    (dict(syl_per_sec=5.5), "faster"),
    (dict(syl_per_sec=2.5), "slower"),
])
def test_relative_notes(change, note):
    assert note in relative_notes(compare_to_usual(sentence(**change), BASE))


def test_normal_sentence_has_no_notes():
    assert relative_notes(compare_to_usual(sentence(loudness_db=-21.0, pitch_hz=104.0), BASE)) == []


def test_energy_rises_with_loud_fast_voice():
    calm = sentence(loudness_db=-26.0, syl_per_sec=3.0)
    intense = sentence(loudness_db=-14.0, syl_per_sec=5.5, pitch_range_st=9.0)
    p = probs(neutral=1.0)
    e_calm = energy(p, calm, compare_to_usual(calm, BASE))
    e_int = energy(p, intense, compare_to_usual(intense, BASE))
    assert e_calm < 0.4
    assert e_int >= 0.66


# ---------------------------------------------------------------- descriptive tone


@pytest.mark.parametrize("emo, en, p, notes, want", [
    ("happy", 0.8, sentence(), [], "excited"),
    ("happy", 0.3, sentence(), [], "warm"),
    ("angry", 0.5, sentence(), [], "frustrated"),
    ("angry", 0.8, sentence(), [], "angry"),
    ("sad", 0.2, sentence(pitch_range_st=1.5), [], "flat / tired"),
    ("fearful", 0.5, sentence(), ["faster"], "anxious"),
    ("neutral", 0.3, sentence(pitch_range_st=1.5), [], "flat / bored"),
    ("neutral", 0.3, sentence(), [], "calm"),
    ("neutral", 0.5, sentence(ending="falling"), [], "confident"),
    ("neutral", 0.8, sentence(), [], "animated"),
])
def test_describe(emo, en, p, notes, want):
    assert describe(emo, 0.9, en, p, notes) == want


def test_low_confidence_is_unclear():
    assert describe("happy", 0.2, 0.5, sentence(), []) == "mixed / unclear"


# ---------------------------------------------------------------- pitch endings


def f0_glide(start_hz, end_hz, n=60, tail=15):
    body = np.full(n - tail, float(start_hz))
    return np.concatenate([body, np.geomspace(start_hz, end_hz, tail)])


def test_rising_and_falling_endings():
    assert _ending(f0_glide(120, 170))[0] == "rising"  # +6 semitones
    assert _ending(f0_glide(120, 85))[0] == "falling"
    assert _ending(f0_glide(120, 122))[0] == "level"
    assert _ending(np.full(8, np.nan))[0] == "unknown"


# ---------------------------------------------------------------- emphasis


def test_emphasis_finds_the_loud_high_word():
    words = [{"word": w, "start": i * 0.4, "end": i * 0.4 + 0.35}
             for i, w in enumerate("I never said that she took money from the box".split())]
    n = int(len(words) * 0.4 / HOP) + 5
    f0, db = np.full(n, 110.0), np.full(n, -25.0)
    loud = words[6]  # "money"
    a, b = int(loud["start"] / HOP), int(loud["end"] / HOP)
    f0[a:b], db[a:b] = 150.0, -12.0
    assert _emphasis(words, Track(f0, db), SyllableCounter("en")) == [6]


def test_no_emphasis_in_flat_sentence():
    words = [{"word": "word", "start": i * 0.4, "end": i * 0.4 + 0.35} for i in range(8)]
    n = 200
    assert _emphasis(words, Track(np.full(n, 110.0), np.full(n, -25.0)), SyllableCounter("en")) == []


# ---------------------------------------------------------------- syllables and speed


@pytest.mark.parametrize("word, n", [("hello", 2), ("time", 1), ("beautiful", 3), ("recording", 3),
                                     ("a", 1), ("2026", 4), ("—", 0)])
def test_syllables(word, n):
    assert SyllableCounter("en").count(word) == n


def test_measure_speed_and_pitch():
    words = [{"word": "hello", "start": 0.0, "end": 0.5}, {"word": "there", "start": 0.5, "end": 1.0}]
    s = {"start": 0.0, "end": 1.0, "words": words, "speaker": "A"}
    n = 60
    p = measure([s], Track(np.full(n, 200.0), np.full(n, -20.0)), "en")[0]
    assert p.syllables == 3 and p.syl_per_sec == 3.0
    assert p.pitch_hz == 200.0 and p.pitch_range_st == 0.0


# ---------------------------------------------------------------- report


def test_marked_text_and_tone_line():
    s = {"text": "I took money.", "words": [{"word": "I"}, {"word": "took"}, {"word": "money."}]}
    assert marked_text(s, [2]) == "I took *money*."
    t = {"tone": "calm", "emotion": "neutral", "emotion_score": 0.9, "emotion_reliable": True,
         "energy": 0.3, "positivity": 0.5, "pitch": "normal", "ending": "rising",
         "vs_usual": ["quieter"], "emotion_windows": []}
    line = tone_line(t, "A")
    assert line == ("calm · neutral 0.90 · energy low · positivity 0.50 · "
                    "rising end (question-like) · quieter than A's usual")
