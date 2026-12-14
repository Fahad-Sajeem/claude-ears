"""Fast tests for validation (no AI models): script diff, number words, loudness,
glitches and the score, on fixed text and generated audio with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from audio_ears import validate as v
from audio_ears.naturalness import chunks
from audio_ears.pipeline import read_script
from audio_ears.report import validation_report
from audio_ears.script import compare, judge_reading, parse_number_words, tokenize

SR = 44_100


def heard(text: str, prob: float = 0.95) -> list[dict]:
    return [{"word": w, "start": i * 0.4, "end": i * 0.4 + 0.35, "probability": prob}
            for i, w in enumerate(text.split())]


# --------------------------------------------------------------------------- numbers as words


@pytest.mark.parametrize("words, want", [
    ("twenty twenty six", ("2026", "year")),
    ("nineteen eighty four", ("1984", "year")),
    ("two zero two six", ("2026", "digits")),
    ("two thousand and twenty six", ("2026", "cardinal")),
    ("four hundred and fifty million", ("450000000", "cardinal")),
    ("three point one four", ("3.14", "decimal")),
    ("twelve", ("12", "cardinal")),
])
def test_parse_number_words(words, want):
    assert parse_number_words(words.split()) == want


def test_tokens_make_written_and_spoken_forms_equal():
    def norms(x):
        return [t.norm for t in tokenize(x)]
    assert norms("It's 12% of $450 million in 2026.") == norms(
        "it is twelve percent of four hundred and fifty million dollars in twenty twenty-six")
    assert norms("We don't go") == ["we", "do", "not", "go"]
    assert norms("the 21st time") == norms("the twenty-first time")
    assert norms("12 % more") == ["12", "percent", "more"]


def test_acronyms_spelled_with_letters_are_joined():
    toks = tokenize("the F.B.I. and N A S A and NASA")
    acr = [(t.norm, t.style) for t in toks if t.kind == "acronym"]
    assert acr == [("fbi", "letters"), ("nasa", "letters"), ("nasa", "word")]


# --------------------------------------------------------------------------- script diff


def test_perfect_match():
    r = compare("Hello there, it is 2026.", heard("Hello there, it's 2026."))
    assert r["accuracy"] == 1.0 and r["differences"] == []


def test_dropped_not_and_changed_number_are_must_fix():
    r = compare("We did not pay 25 dollars today.", heard("We did pay 35 dollars today."))
    by = {(d["kind"], d["script"]): d for d in r["differences"]}
    assert by[("missing", "not")]["severity"] == "must"
    changed = by[("changed", "25")]
    assert changed["severity"] == "must" and changed["heard"] == "35"
    assert changed["time"] == pytest.approx(1.2)


def test_small_differences_are_nice_to_fix():
    r = compare("So the plan is simple.", heard("So um the plan is simple."))
    assert [(d["kind"], d["severity"]) for d in r["differences"]] == [("extra", "nice")]
    r = compare("A grey colour scheme.", heard("A gray colour scheme."))
    assert r["differences"][0]["severity"] == "nice"


def test_content_word_change_is_should_and_long_change_is_must():
    r = compare("The red car stopped.", heard("The blue car stopped."))
    assert r["differences"][0]["severity"] == "should"
    r = compare("We will meet on the hill tomorrow.", heard("We will go somewhere else entirely."))
    assert any(d["severity"] == "must" for d in r["differences"])


def test_missing_word_time_sits_between_neighbours():
    r = compare("one big apple pie", heard("one apple pie"))
    d = r["differences"][0]
    assert d["kind"] == "missing" and 0.35 <= d["time"] <= 0.4


# --------------------------------------------------------------------------- readings


def target(script, norm, kind="number"):
    return {"script": script, "norm": norm, "kind": kind, "start": 1.0, "end": 2.0}


def test_year_read_digit_by_digit_is_flagged():
    r = judge_reading(target("2027", "2027"), "opens in two zero two seven")
    assert r["style"] == "digits" and r["severity"] == "should"
    assert "twenty twenty-seven" in r["problem"]


def test_good_readings_pass():
    assert judge_reading(target("2027", "2027"), "in twenty twenty seven")["problem"] is None
    assert judge_reading(target("2027", "2027"), "in two thousand and twenty seven")["problem"] is None
    assert judge_reading(target("$450 million", "450000000"),
                         "to four hundred and fifty million dollars")["problem"] is None
    assert judge_reading(target("12%", "12"), "grew by twelve percent")["problem"] is None


def test_wrong_value_and_missing_percent():
    assert judge_reading(target("15%", "15"), "grew by twelve percent")["severity"] == "must"
    r = judge_reading(target("12%", "12"), "grew by twelve")
    assert "percent" in r["problem"]


def test_acronym_reading_style():
    assert judge_reading(target("NASA", "nasa", "acronym"), "at NASA today")["style"] == "word"
    assert judge_reading(target("NASA", "nasa", "acronym"), "at N.A.S.A. today")["style"] == "letters"


# --------------------------------------------------------------------------- audio checks


def tone(seconds=3.0, amp=0.1, freq=997.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_loudness_follows_level_and_target():
    loud = v.loudness(tone(amp=0.5), SR)
    quiet = v.loudness(tone(amp=0.25), SR)
    assert loud["lufs"] - quiet["lufs"] == pytest.approx(6.0, abs=0.2)
    assert v.loudness(tone(amp=0.5), SR, "broadcast")["target_lufs"] == -23
    assert any("too quiet" in i["text"] for i in v.loudness_issues(v.loudness(tone(amp=0.01), SR)))


def test_true_peak_over_limit():
    lv = v.loudness(tone(amp=0.99), SR)
    assert lv["true_peak_db"] > -1
    assert any("peaks reach" in i["text"] for i in v.loudness_issues(lv))


def test_clipping_found_where_planted():
    x = tone(amp=0.5)
    x[SR:SR + 400] = np.clip(x[SR:SR + 400] * 4, -1, 1)
    spans = v.clipping(x, SR)
    assert len(spans) == 1 and spans[0]["start"] == pytest.approx(1.0, abs=0.01)
    assert v.clipping(tone(amp=0.5), SR) == []


def test_clicks_found_but_not_in_smooth_sound():
    rng = np.random.default_rng(0)
    x = tone(amp=0.2, freq=220) + rng.normal(0, 0.002, int(3 * SR)).astype(np.float32)
    assert v.clicks(x, SR) == []
    for t in (0.7, 1.9):
        i = int(t * SR)
        x[i:i + 3] += 0.6
    found = [c["start"] for c in v.clicks(x, SR)]
    assert found == pytest.approx([0.7, 1.9], abs=0.005)


def test_dropout_inside_speech():
    x = tone(amp=0.2)
    x[int(1.5 * SR):int(1.55 * SR)] = 0.0
    d = v.dropouts(x, SR, [{"start": 0.5, "end": 2.5}])
    assert len(d) == 1 and d[0]["start"] == pytest.approx(1.5, abs=0.005)
    assert v.dropouts(x, SR, [{"start": 0.0, "end": 1.0}]) == []


def test_bandwidth_spots_phone_like_sound():
    from scipy.signal import resample_poly

    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.1, 3 * SR)
    # an 8 kHz phone recording converted up to 44.1 kHz: nothing above 4 kHz
    phone = resample_poly(rng.normal(0, 0.1, 3 * 8000), 441, 80)
    speech = [{"start": 0.0, "end": 3.0}]
    assert v.bandwidth(phone, SR, speech) < 5500
    assert v.bandwidth(noise, SR, speech) > 15000
    assert v.glitch_issues([], [], [], v.bandwidth(phone, SR, speech), 3.0)[0]["severity"] == "should"


def test_unclear_words_grouped():
    sents = [{"words": [{"word": "a", "start": 0, "end": 0.3, "probability": 0.9},
                        {"word": "blurb", "start": 0.4, "end": 0.7, "probability": 0.2},
                        {"word": "glorp", "start": 0.8, "end": 1.0, "probability": 0.3},
                        {"word": "fine", "start": 1.1, "end": 1.3, "probability": 0.95}]}]
    out = v.unclear_words(sents, [])
    assert len(out) == 1 and "blurb glorp" in out[0]["text"] and out[0]["severity"] == "should"


# --------------------------------------------------------------------------- score and report


def test_score_weights_and_cap():
    assert v.score([]) == 100
    assert v.score([v.issue("script", "must", "x"), v.issue("noise", "nice", "y")]) == 84
    many = [v.issue("glitch", "must", "x")] * 10
    assert v.score(many) == 100 - v.CHECK_CAP
    assert v.verdict(95, []) == "ready to publish"
    assert v.verdict(80, [v.issue("script", "must", "x")]) == "needs fixes before publishing"


def test_naturalness_issues_and_chunks():
    nat = {"mos": 2.2, "chunks": [{"start": 0, "end": 5, "mos": 2.2}]}
    assert v.naturalness_issues(nat)[0]["severity"] == "must"
    parts = chunks([{"start": 0, "end": 1.5}, {"start": 1.7, "end": 3.0}, {"start": 3.2, "end": 25.0}])
    assert all(1.0 <= b - a <= 15 for a, b in parts)
    assert parts[0][0] == 0 and parts[-1][1] == pytest.approx(25.0)


def test_read_script_from_file(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("Hello world.", encoding="utf-8")
    assert read_script(str(f)) == "Hello world."
    assert read_script("Just text.") == "Just text."
    assert read_script("   ") is None


def test_validation_report_layout():
    a = {"duration": 10.0, "sentences": [], "speakers": []}
    r = {"score": 80, "verdict": "nearly ready", "has_script": False, "script": None, "readings": [],
         "naturalness": {"mos": 3.9}, "noise": {"verdict": "clean"},
         "loudness": {"lufs": -20.0, "true_peak_db": -3.0, "target": "youtube", "target_lufs": -14.0},
         "issues": [v.issue("loudness", "should", "too quiet"), v.issue("glitch", "nice", "click", 1.0, 1.01)]}
    text = validation_report(a, r)
    assert text.startswith("Validation: 80/100")
    assert "Should fix (1):" in text and "Nice to fix (1):" in text and "No script given" in text


def test_chunks_fold_a_short_last_piece_with_two_groups():
    from audio_ears.naturalness import chunks

    # two sentences: the second is too short alone and joins the first (used to crash)
    got = chunks([{"start": 0.0, "end": 5.0}, {"start": 8.0, "end": 9.0}])
    assert got == [(0.0, 9.0)]


def test_spelling_variants_are_not_word_changes():
    from audio_ears.script import compare

    heard = [{"word": w, "start": i, "end": i + 0.5, "probability": 0.9}
             for i, w in enumerate("Mrs. Brown loved lovemaking stories and 3 ,000 birds forever".split())]
    r = compare("missus brown loved love making stories and three thousand birds for ever", heard)
    sev = {d["script"]: d["severity"] for d in r["differences"]}
    assert all(v == "nice" for v in sev.values()), r["differences"]
    assert "three thousand" not in sev and "missus" not in sev


def test_used_to_is_said_with_st():
    from audio_ears.pronounce import EXTRA_FORMS

    assert ["Y", "UW1", "S", "T"] in EXTRA_FORMS["used"]


def test_faint_clicks_are_only_nice_to_fix():
    import numpy as np

    from audio_ears.validate import clicks, glitch_issues

    sr = 16_000
    rng = np.random.default_rng(3)
    t = np.arange(sr * 4) / sr
    voice = (0.1 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)).astype(np.float32)
    voice += 1e-4 * rng.standard_normal(len(voice)).astype(np.float32)
    loud, faint = int(1.5 * sr), int(3.5 * sr)  # both in the quiet half-cycles
    voice[loud] += 0.5
    voice[faint] += 0.04  # below the voice's level (its peaks are 0.1)
    found = clicks(voice, sr)
    assert len(found) == 2
    issues = sorted(glitch_issues([], found, [], None, 4.0), key=lambda i: i["time"])
    assert [i["severity"] for i in issues] == ["should", "nice"]
    assert "faint click" in issues[1]["text"]


def test_split_decimal_amount_is_joined():
    from audio_ears.script import compare

    heard = [{"word": w, "start": i, "end": i + 0.5, "probability": 0.9}
             for i, w in enumerate(["It", "costs", "$4", ".99", "a", "month."])]
    assert compare("It costs $4.99 a month.", heard)["differences"] == []


def test_balance_only_counts_seconds_with_music():
    import numpy as np

    from audio_ears.music import voice_music_balance

    sr = 8000
    voice = np.full(sr * 10, 0.1, np.float32)
    leak = np.full(sr * 10, 0.2, np.float32)  # louder than the voice everywhere
    b = voice_music_balance(voice, leak, sr, [{"start": 0, "end": 10}], music_regions=[{"start": 0, "end": 3}])
    assert b["checked_seconds"] == 3
    assert all(p["end"] <= 3.5 for p in b["problems"])


def test_dollars_and_cents_is_a_correct_reading():
    from audio_ears.script import judge_reading

    target = {"kind": "number", "norm": "4.99", "script": "$4.99"}
    assert judge_reading(target, "costs four dollars and ninety nine cents")["problem"] is None
    assert judge_reading(target, "costs five dollars")["severity"] == "must"
