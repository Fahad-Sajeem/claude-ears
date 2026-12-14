"""Singing measurements on generated songs: a voice-like singer over piano, bass and
drums at 120 BPM in C major, clean and with three planted mistakes (a note 35 cents
sharp, an F# held over a C chord, three notes sung 130 ms late).

The vocal and backing are given as separate tracks: the voice/music separation model
is trained on real voices and doesn't recognise the synthetic singer as one, so it is
left out here (test_singing_e2e runs the whole pipeline with these tracks).
"""

from __future__ import annotations

import pytest

from audio_ears import singing as sg
from tests.synth import song, sung

SR = 44100
CHORDS = ("C", "G", "Am", "F")
LINES = {"C": (64, 67, 72), "G": (62, 71, 67), "Am": (64, 69, 72), "F": (65, 69, 72)}  # chord tones


def melody(bad: bool) -> list[tuple]:
    notes = []
    for bar in range(8):
        shift = 0.13 if (bad and bar == 6) else 0.0  # bar 7 comes in late
        for k, m in enumerate(LINES[CHORDS[bar % 4]]):
            cents = 35 if (bad and bar == 1 and k == 1) else 0  # B4 sharp
            if bad and bar == 4 and k == 1:
                m = 66  # F# over a C chord
            notes.append((m, bar * 2.0 + k * 0.5 + shift, 0.45, cents))
    return notes


def tracks(bad: bool):
    backing = song(chords=CHORDS, bpm=120, bars=8) * 0.5
    vocal = sung(melody(bad), total=len(backing) / SR)[: len(backing)] * 0.8
    return vocal, backing


@pytest.fixture(scope="module")
def clean():
    return sg.measure(*tracks(False), SR, log=lambda m: None)


@pytest.fixture(scope="module")
def bad():
    return sg.measure(*tracks(True), SR, log=lambda m: None)


def test_notes_key_and_beat_are_measured(clean):
    assert len(clean["notes"]) == 24
    assert [round(n["midi"]) for n in clean["notes"][:3]] == [64, 67, 72]
    assert all(abs(n["midi"] - round(n["midi"])) < 0.12 for n in clean["notes"])
    assert clean["backing_key"]["key"] == "C major"
    assert clean["beat"]["steady"] and 115 <= clean["beat"]["tempo_bpm"] <= 125
    assert abs(clean["tuning"]) < 0.1


def test_clean_song_has_no_issues(clean):
    issues, s = sg.judge(clean)
    assert issues == [], issues
    assert s["style"] == "pop" and s["in_tune_share"] == 1.0


def test_planted_mistakes_are_caught(bad):
    issues, s = sg.judge(bad)
    found = {i["check"]: i for i in issues}
    assert set(found) == {"pitch", "key", "timing"}, issues
    assert "B4 sharp" in found["pitch"]["text"] and abs(found["pitch"]["time"] - 2.5) < 0.1
    assert "F#4" in found["key"]["text"] and abs(found["key"]["time"] - 8.5) < 0.1
    assert "late" in found["timing"]["text"] and abs(found["timing"]["time"] - 12.13) < 0.1


def test_a_cappella_takes_key_from_the_voice():
    vocal, _ = tracks(False)
    m = sg.measure(vocal, None, SR, log=lambda m: None)
    issues, s = sg.judge(m)
    assert not m["has_backing"] and s["key"] in ("C major", "A minor") and s["key_source"] == "the voice"
    assert "no steady beat" in s["timing_note"]
    assert not [i for i in issues if i["check"] in ("pitch", "key")]
