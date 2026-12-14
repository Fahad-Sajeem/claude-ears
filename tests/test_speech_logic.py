"""Fast tests for the speech logic (no models needed)."""

from __future__ import annotations

import numpy as np
import pytest

from audio_ears.report import ts, transcript_lines, understanding_report
from audio_ears.speakers import cluster, label_name
from audio_ears.transcribe import Word, split_sentences
from audio_ears.vad import Region, find_pauses


# ---------------------------------------------------------------- pauses


def test_pauses_are_classified_by_length():
    regions = [Region(0.5, 2.0), Region(2.2, 3.0), Region(4.0, 5.0), Region(7.5, 8.0), Region(13.0, 14.0)]
    pauses = find_pauses(regions, total_duration=14.0)
    got = [(p.kind, p.position, p.duration) for p in pauses]
    assert got == [
        ("pause", "start", 0.5),       # leading silence
        ("pause", "middle", 1.0),      # 3.0 → 4.0
        ("long", "middle", 2.5),       # 5.0 → 7.5
        ("dead_air", "middle", 5.0),   # 8.0 → 13.0
    ]  # the 0.2 s gap is normal breathing, ignored


def test_no_speech_is_all_silence():
    pauses = find_pauses([], total_duration=6.0)
    assert len(pauses) == 1 and pauses[0].kind == "dead_air"


# ---------------------------------------------------------------- sentences


def _words(spec):
    return [Word(w, s, e, 0.9) for w, s, e in spec]


def test_sentences_split_on_punctuation_and_silence():
    words = _words([
        ("Hello", 0.0, 0.4), ("there.", 0.5, 0.9),
        ("How", 1.0, 1.2), ("are", 1.3, 1.4), ("you", 1.5, 1.7),
        ("Fine", 3.0, 3.3), ("thanks!", 3.4, 3.8),  # 1.3 s gap ends "How are you"
    ])
    sentences = split_sentences(words)
    assert [s.text for s in sentences] == ["Hello there.", "How are you", "Fine thanks!"]
    assert (sentences[1].start, sentences[1].end) == (1.0, 1.7)


def test_sentence_text_fixes_spacing_before_punctuation():
    sentences = split_sentences(_words([("Wait", 0, 0.3), (",", 0.3, 0.35), ("what", 0.4, 0.6), ("?", 0.6, 0.65)]))
    assert sentences[0].text == "Wait, what?"


# ---------------------------------------------------------------- speakers


def test_cluster_finds_two_voices():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=192), rng.normal(size=192)
    emb = np.stack([v + rng.normal(scale=0.2, size=192) for v in (a, a, b, a, b, b)])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ids = cluster(emb)
    assert len(set(ids)) == 2
    assert ids[0] == ids[1] == ids[3] and ids[2] == ids[4] == ids[5]


def test_cluster_respects_given_speaker_count():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(6, 192))
    assert len(set(cluster(emb, num_speakers=3))) == 3
    assert set(cluster(emb, num_speakers=1)) == {0}


def test_label_names():
    assert [label_name(i) for i in (0, 1, 25, 26)] == ["A", "B", "Z", "AA"]


# ---------------------------------------------------------------- report


def _analysis():
    sentences = [
        {"start": 0.0, "end": 1.3, "speaker": "A", "text": "Welcome back."},
        {"start": 1.8, "end": 4.5, "speaker": "A", "text": "Today we talk sound."},
        {"start": 6.3, "end": 7.8, "speaker": "B", "text": "Thanks for having me."},
    ]
    # VAD edges differ slightly from Whisper's, as in real files
    pauses = [
        {"start": 1.37, "end": 2.18, "duration": 0.81, "kind": "pause", "position": "middle"},
        {"start": 4.67, "end": 6.66, "duration": 1.99, "kind": "pause", "position": "middle"},
    ]
    return {"language": "en", "language_probability": 0.99, "duration": 8.0, "words": 10,
            "words_per_minute": 150, "sentences": sentences, "pauses": pauses,
            "speakers": [{"speaker": "A", "share": 60, "talk_time": 4.0, "sentences": 2},
                         {"speaker": "B", "share": 40, "talk_time": 1.5, "sentences": 1}]}


def test_pauses_shown_between_the_right_sentences():
    lines = transcript_lines(_analysis())
    assert lines == [
        "[0:00.0–0:01.3] A: Welcome back.",
        "   (pause 0.8 s)",
        "[0:01.8–0:04.5] A: Today we talk sound.",
        "   (pause 2.0 s)",
        "[0:06.3–0:07.8] B: Thanks for having me.",
    ]


def test_pause_inside_a_sentence_stays_on_that_line():
    a = _analysis()
    a["sentences"][2]["end"] = 9.5
    a["pauses"].append({"start": 7.9, "end": 8.7, "duration": 0.8, "kind": "pause", "position": "middle"})
    lines = transcript_lines(a)
    assert lines[-1] == "[0:06.3–0:09.5] B: Thanks for having me.  (pause inside: 0.8 s)"
    assert lines[-2] == "   (pause 2.0 s)"


def test_report_shortens_long_transcripts():
    report = understanding_report(_analysis(), max_chars=60, full_path="out.txt")
    assert "English (99%) · 2 speakers" in report
    assert "Full transcript: out.txt" in report
    assert "Thanks for having me" not in report


@pytest.mark.parametrize("sec, text", [(4.25, "0:04.2"), (62.0, "1:02.0"), (3723.5, "1:02:03.5")])
def test_timestamps(sec, text):
    assert ts(sec) == text


def test_loud_gaps_are_sound_not_dead_air():
    import numpy as np

    from audio_ears.vad import Region, find_pauses, mark_sound_gaps

    sr = 16_000
    rng = np.random.default_rng(0)
    audio = np.zeros(sr * 20, np.float32)
    speech = [Region(0.0, 4.0), Region(9.0, 12.0), Region(17.0, 20.0)]
    for r in speech:
        audio[int(r.start * sr):int(r.end * sr)] = 0.1 * rng.standard_normal(int((r.end - r.start) * sr))
    audio[int(4.0 * sr):int(9.0 * sr)] = 0.08 * rng.standard_normal(5 * sr)  # applause-loud gap
    audio += 0.0005 * rng.standard_normal(len(audio)).astype(np.float32)  # quiet floor in the other gap
    pauses = mark_sound_gaps(find_pauses(speech, 20.0), speech, audio, sr)
    loud, quiet = [p for p in pauses if p.position == "middle"]
    assert loud.kind == "sound" and loud.level_db > -5
    assert quiet.kind == "dead_air" and quiet.level_db < -30


def test_noisy_recording_keeps_its_pauses():
    """Steady background noise fills every gap equally: that's a noisy room, not applause."""
    import numpy as np

    from audio_ears.vad import Region, find_pauses, mark_sound_gaps

    sr = 16_000
    rng = np.random.default_rng(1)
    audio = (0.05 * rng.standard_normal(sr * 12)).astype(np.float32)  # noise everywhere
    speech = [Region(0.0, 4.0), Region(8.0, 12.0)]
    for r in speech:
        audio[int(r.start * sr):int(r.end * sr)] += 0.1 * rng.standard_normal(int((r.end - r.start) * sr))
    (gap,) = [p for p in mark_sound_gaps(find_pauses(speech, 12.0), speech, audio, sr) if p.position == "middle"]
    assert gap.kind == "dead_air"
