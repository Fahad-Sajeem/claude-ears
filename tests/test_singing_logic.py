"""Singing rules on hand-made measurements and pitch tracks (no audio models)."""

from __future__ import annotations

import numpy as np
import pytest

from audio_ears import singing as sg


def note(midi, start, dur=0.45, backing=None, **kw):
    d = {"start": start, "end": round(start + dur, 3), "midi": midi, "vibrato": 0.3, "vibrato_hz": 5.5,
         "jitter": 2.0, "wobble": 15.0, "backing": backing or [0.0] * 12}
    d.update(kw)
    return d


def song_measure(notes, beats=None, steady=True, gap=3.0, tuning=0.0, key="C major", attacks=None):
    beats = beats if beats is not None else [round(0.5 * k, 3) for k in range(40)]
    return {"notes": notes, "vocal_time": 20.0, "voiced_time": 15.0, "active": [], "attacks": attacks or [],
            "has_backing": True, "backing_key": {"key": key, "mode": key.split()[1], "confidence": 0.8},
            "vocal_key": None, "tuning": tuning, "beat": {"tempo_bpm": 120.0, "beats": beats, "steady": steady},
            "vocal_over_backing_db": gap}


def c_major_melody(n=12, start=0.0):
    pcs = [60, 62, 64, 65, 67, 69, 71, 72]
    return [note(pcs[k % len(pcs)], start + 0.5 * k) for k in range(n)]


def checks(issues):
    return sorted(i["check"] for i in issues)


# --------------------------------------------------------------------------- notes from a pitch track


def test_segment_notes_with_vibrato_and_gaps():
    t = np.arange(0, 2.0, sg.HOP)
    midi = np.where(t < 1.0, 60.0, 64.0) + 0.3 * np.sin(2 * np.pi * 5.5 * t)
    midi[(t > 1.4) & (t < 1.5)] = np.nan  # a breath
    notes = sg.segment_notes(midi.astype(np.float32))
    assert [round(n["midi"]) for n in notes] == [60, 64, 64]
    assert abs(notes[0]["end"] - 1.0) < 0.1
    assert 0.2 < notes[0]["vibrato"] < 0.4 and 4 < notes[0]["vibrato_hz"] < 7


def test_tiny_unvoiced_gap_is_bridged():
    midi = np.full(100, 62.0, dtype=np.float32)
    midi[50:53] = np.nan  # 30 ms: a consonant inside a held note
    assert len(sg.segment_notes(midi)) == 1


def test_active_spans_follow_the_loud_parts():
    db = np.full(300, -80.0)
    db[50:150] = -20
    db[250:310] = -25
    spans = sg.active_spans(db)
    assert len(spans) == 2 and spans[0][0] == pytest.approx(0.4, abs=0.01)


def test_tuning_from_notes_finds_a_low_tuned_song():
    notes = [note(m - 0.2, k * 0.5) for k, m in enumerate([60, 62, 64, 65, 67, 69])]
    assert sg.tuning_from_notes(notes) == pytest.approx(-0.2, abs=0.01)


def test_key_from_notes_and_parse_key():
    notes = c_major_melody(16)
    assert sg.key_from_notes(notes)["key"] in ("C major", "A minor")
    assert sg.parse_key("A minor") == (9, "minor")
    assert sg.parse_key("F#") == (6, "major")
    assert sg.parse_key("Bbm") == (10, "minor")
    with pytest.raises(ValueError):
        sg.parse_key("H dorian")


def test_scale_minor_allows_raised_sixth_and_seventh():
    a_minor = sg.scale(9, "minor")
    assert {9, 11, 0, 2, 4, 5, 7} <= a_minor and 8 in a_minor and 6 in a_minor
    assert 1 not in a_minor


# --------------------------------------------------------------------------- beat helpers


def test_grid_points_straight_and_swung():
    straight = sg.grid_points([0.0, 0.5, 1.0], 2, swing=False)
    assert list(straight) == [0.0, 0.25, 0.5, 0.75, 1.0]
    swung = sg.grid_points([0.0, 0.6], 2, swing=True)
    assert swung[1] == pytest.approx(0.4)


def test_onset_offsets_sign_and_outside_grid():
    pts = np.array([0.0, 0.5, 1.0])
    off = sg.onset_offsets([0.52, 0.98, 3.0], pts)
    assert off[0] == pytest.approx(0.02) and off[1] == pytest.approx(-0.02) and np.isnan(off[2])


def test_off_beat_runs_need_three_in_a_row():
    on = [0, 1, 2, 3, 4, 5, 6]
    dev = np.array([0.0, 0.1, 0.11, 0.12, 0.0, 0.1, 0.0])
    runs = sg.off_beat_runs(on, dev, 0.07)
    assert len(runs) == 1 and [t for t, _ in runs[0]] == [1, 2, 3]


# --------------------------------------------------------------------------- judging


def test_clean_pop_song_has_no_issues():
    issues, s = sg.judge(song_measure(c_major_melody(16)))
    assert issues == []
    assert s["style"] == "pop" and s["in_tune_share"] == 1.0 and s["key"] == "C major"


def test_out_of_tune_note_and_overall_flat():
    notes = c_major_melody(12)
    notes[3]["midi"] = 65 + 0.33
    issues, s = sg.judge(song_measure(notes))
    assert [i["text"] for i in issues] == ["held F4 sharp by 33 cents"]
    assert issues[0]["severity"] == "nice"
    flat = [dict(n, midi=n["midi"] - 0.2) for n in c_major_melody(12)]
    issues, _ = sg.judge(song_measure(flat))
    assert any("flat overall" in i["text"] for i in issues)


def test_song_tuning_is_used_as_reference():
    low = [dict(n, midi=n["midi"] - 0.2) for n in c_major_melody(12)]
    issues, s = sg.judge(song_measure(low, tuning=-0.2))
    assert issues == [] and s["tuning_cents"] == -20


def test_nearly_half_way_note_is_described_as_between():
    notes = c_major_melody(12)
    notes[6]["midi"] = 71.45
    issues, _ = sg.judge(song_measure(notes))
    assert "between B4 and C5" in issues[0]["text"] and issues[0]["severity"] == "should"


def test_off_key_note_unless_the_music_plays_it():
    notes = c_major_melody(12)
    notes[4] = note(66, 2.0, dur=0.6)  # F# held in C major
    issues, _ = sg.judge(song_measure(notes))
    assert checks(issues) == ["key"] and issues[0]["severity"] == "should"
    chord = [0.0] * 12
    chord[6] = 1.0  # the band plays F# there (a D chord): fine
    notes[4] = note(66, 2.0, dur=0.6, backing=chord)
    assert sg.judge(song_measure(notes))[0] == []


def test_blue_notes_are_fine_in_jazz_and_rnb_but_not_pop():
    notes = c_major_melody(12)
    notes[2] = note(63, 1.0, dur=0.6)  # Eb, the blue third in C
    assert checks(sg.judge(song_measure(notes), style="pop")[0]) == ["key"]
    assert sg.judge(song_measure(notes), style="jazz")[0] == []
    assert sg.judge(song_measure(notes), style="rnb")[0] == []


def test_given_key_wins():
    notes = c_major_melody(12)
    _, s = sg.judge(song_measure(notes), key="G major")
    assert s["key"] == "G major" and s["key_source"] == "given"


def test_late_stretch_is_flagged_relative_to_usual_placement():
    notes = [dict(n, start=n["start"] + 0.03, end=n["end"] + 0.03) for n in c_major_melody(16)]
    issues, s = sg.judge(song_measure(notes))
    assert issues == [] and s["behind_beat_ms"] == 30  # laid back but steady: fine
    for k in (8, 9, 10):  # 80 ms later than usual (still under half an eighth note, so not ambiguous)
        notes[k] = dict(notes[k], start=notes[k]["start"] + 0.08, end=notes[k]["end"] + 0.08)
    issues, _ = sg.judge(song_measure(notes))
    assert checks(issues) == ["timing"] and "late by about 80 ms" in issues[0]["text"]
    assert issues[0]["severity"] == "nice"
    for k in (8, 9, 10):
        notes[k] = dict(notes[k], start=notes[k]["start"] - 0.22, end=notes[k]["end"] - 0.22)
    issues, _ = sg.judge(song_measure(notes))
    assert "early (rushed) by about 140 ms" in issues[0]["text"] and issues[0]["severity"] == "should"


def test_no_steady_beat_skips_timing():
    issues, s = sg.judge(song_measure(c_major_melody(12), steady=False))
    assert "timing not judged" in s["timing_note"]


def test_rap_is_detected_and_pitch_not_judged():
    notes = [note(55 + (k % 5) * 0.7, 0.25 * k, dur=0.1) for k in range(60)]  # short spoken syllables
    attacks = [round(0.25 * k, 3) for k in range(60)]
    issues, s = sg.judge(song_measure(notes, attacks=attacks))
    assert s["style"] == "rap" and "pitch not judged" in s["pitch_note"]
    assert not [i for i in issues if i["check"] in ("pitch", "key")]


def test_autotune_detected_and_robotic_warning_only_when_not_the_style():
    snapped = [dict(n, vibrato=0.0, wobble=1.0, dur=None) for n in c_major_melody(12)]
    _, s = sg.judge(song_measure(snapped))
    assert s["style"] == "autotune"
    issues, _ = sg.judge(song_measure(snapped), style="pop")
    assert any("robotic" in i["text"] for i in issues)


def test_classical_wide_vibrato_and_free_tempo():
    notes = [dict(n, vibrato=1.4) for n in c_major_melody(12)]
    assert any("vibrato" in i["text"] for i in sg.judge(song_measure(notes), style="pop")[0])
    issues, s = sg.judge(song_measure(notes), style="classical")
    assert issues == [] and "free tempo" in s["timing_note"]


def test_garbled_pitch_and_buried_vocal():
    notes = c_major_melody(12)
    notes[5]["jitter"] = 30.0
    issues, _ = sg.judge(song_measure(notes, gap=-12.0))
    assert checks(issues) == ["mix", "vocal"]
    assert any(i["severity"] == "should" for i in issues if i["check"] == "mix")


def test_no_voice_found():
    m = song_measure([])
    m["voiced_time"] = 0.0
    issues, s = sg.judge(m)
    assert issues == [] and "no clear singing voice" in s["pitch_note"]


def test_unknown_style_is_refused():
    with pytest.raises(ValueError):
        sg.judge(song_measure(c_major_melody(8)), style="polka")


def test_report_lines():
    from audio_ears.report import singing_lines

    _, s = sg.judge(song_measure(c_major_melody(16)))
    lines = singing_lines(s)
    assert lines[0].startswith("Singing: treated as pop / ballad (auto: sung")
    assert "key C major (from the music)" in lines[0]
    assert "100% of 16 held notes in tune" in lines[1] and "120 BPM" in lines[1]
