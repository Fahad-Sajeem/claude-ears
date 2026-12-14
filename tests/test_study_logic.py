"""Fast tests for the study report (no AI models): hand-built analyses with known answers."""

from __future__ import annotations

from audio_ears import study
from audio_ears.report import sparkline, study_report


def make(specs, pauses=(), sounds=None, duration=None):
    """specs: (start, end, speaker, energy, emotion, score) per sentence, plus optional
    extra keys as a 7th item (dict merged into the tone)."""
    sents, tones = [], []
    for spec in specs:
        start, end, spk, en, emo, score = spec[:6]
        extra = spec[6] if len(spec) > 6 else {}
        n = max(4, int((end - start) * 2.5))
        step = (end - start) / n
        words = [{"word": f"w{k}", "start": start + k * step, "end": start + (k + 1) * step}
                 for k in range(n)]
        sents.append({"start": start, "end": end, "speaker": spk, "text": f"sentence at {start:g}",
                      "words": words})
        t = {"emotion": emo, "emotion_score": score, "emotion_reliable": True, "emotion_windows": [],
             "tone": "calm" if en < 0.4 else "animated" if en >= 0.66 else "neutral",
             "energy": en, "positivity": 0.5, "pitch": "normal", "ending": "falling",
             "vs_usual": [], "emphasis": [], "emphasis_idx": [],
             "prosody": {"syl_per_sec": 4.0}}
        t.update(extra)
        tones.append(t)
    talk: dict[str, float] = {}
    for s in sents:
        talk[s["speaker"]] = talk.get(s["speaker"], 0) + s["end"] - s["start"]
    total = sum(talk.values()) or 1
    profiles = []
    for spk in talk:
        emos: dict[str, float] = {}
        for s, t in zip(sents, tones):
            if s["speaker"] == spk:
                emos[t["emotion"]] = emos.get(t["emotion"], 0) + s["end"] - s["start"]
        top = sorted(emos.items(), key=lambda kv: -kv[1])
        profiles.append({"speaker": spk, "main_emotions": [{"emotion": e, "share": 50} for e, _ in top],
                         "energy": 0.5, "positivity": 0.5, "pitch_hz": 120.0, "pitch_style": "normal",
                         "speed_syl_per_sec": 4.0, "loudness_db": -20.0})
    return {
        "duration": duration or (sents[-1]["end"] + 1 if sents else 10.0),
        "language": "en", "language_probability": 1.0, "words": sum(len(s["words"]) for s in sents),
        "words_per_minute": 150, "sentences": sents, "tones": tones,
        "speakers": [{"speaker": k, "talk_time": v, "share": round(100 * v / total), "sentences": 1}
                     for k, v in sorted(talk.items(), key=lambda kv: -kv[1])],
        "profiles": profiles, "pauses": list(pauses), "sounds": sounds or {},
    }


def steady(n=12, spk="A", energy=0.5, gap=0.3, length=4.0):
    out, t = [], 0.0
    for _ in range(n):
        out.append((t, t + length, spk, energy, "neutral", 0.9))
        t += length + gap
    return out


def pause(start, end):
    d = round(end - start, 3)
    kind = "dead_air" if d >= 4 else "long" if d >= 2 else "pause"
    return {"start": start, "end": end, "duration": d, "kind": kind, "position": "middle"}


# --------------------------------------------------------------------------- flat files


def test_flat_recording_is_steady_with_no_invented_moments():
    st = study.build(make(steady()))
    assert st["arc"]["energy_shape"] == "steady"
    assert st["arc"]["turns"] == []
    assert st["moments"] == []
    assert "No clear turning points" in study_report(make(steady()), st)


def test_tiny_wobble_is_still_steady():
    specs = [(s, e, spk, 0.5 + (0.03 if i % 2 else -0.03), emo, sc)
             for i, (s, e, spk, _, emo, sc) in enumerate(steady())]
    st = study.build(make(specs))
    assert st["arc"]["energy_shape"] == "steady"
    assert not [m for m in st["moments"] if m["kind"] in ("energy peak", "calmest point")]


# --------------------------------------------------------------------------- arc and peaks


def test_building_energy_and_peak():
    specs = [(s, e, spk, 0.3 + 0.04 * i, emo, sc) for i, (s, e, spk, _, emo, sc) in enumerate(steady())]
    specs[-2] = (*specs[-2][:3], 0.9, "neutral", 0.9)
    a = make(specs)
    st = study.build(a)
    assert st["arc"]["energy_shape"] == "builds up"
    peak = [m for m in st["moments"] if m["kind"] == "energy peak"]
    assert peak and abs(peak[0]["time"] - a["sentences"][-2]["start"]) < 5


def test_rise_then_fall_and_turning_point():
    energies = [0.3] * 4 + [0.8] * 4 + [0.3] * 4
    specs = [(s, e, spk, en, emo, sc) for (s, e, spk, _, emo, sc), en in zip(steady(), energies)]
    st = study.build(make(specs))
    assert st["arc"]["energy_shape"] == "rises then falls"
    whats = [t["what"] for t in st["arc"]["turns"]]
    assert "energy rises" in whats and "energy drops" in whats


def test_long_sentence_uses_emotion_windows():
    specs = steady(6)
    windows = [{"start": 0, "end": 5, "label": "happy", "score": 0.9},
               {"start": 5, "end": 25, "label": "sad", "score": 0.9}]
    specs.append((30.0, 55.0, "A", 0.5, "happy", 0.9, {"emotion_windows": windows}))
    parts = study.arc_parts(make(specs))
    assert parts[-1]["emotion"] == "sad"  # the window, not the sentence's single label


def test_sparkline_is_absolute_scale():
    assert sparkline([0.0, 0.5, 0.99, None]) == "▁▅█·"


# --------------------------------------------------------------------------- moments


def test_mood_shift_is_per_speaker():
    # A is always neutral and B always happy: alternating speakers is not a mood shift.
    specs = []
    for i in range(10):
        spk, emo = ("A", "neutral") if i % 2 == 0 else ("B", "happy")
        specs.append((i * 4.0, i * 4.0 + 3.5, spk, 0.5, emo, 0.95))
    st = study.build(make(specs))
    assert not [m for m in st["moments"] if m["kind"] in ("mood shift", "strong emotion")]


def test_unusual_emotion_for_the_speaker_is_a_moment():
    specs = steady()
    specs[6] = (*specs[6][:3], 0.5, "angry", 0.9)
    st = study.build(make(specs))
    kinds = {m["kind"] for m in st["moments"]}
    assert kinds & {"mood shift", "strong emotion"}


def test_unreliable_emotion_is_ignored():
    specs = steady()
    specs[6] = (*specs[6][:3], 0.5, "angry", 0.95, {"emotion_reliable": False})
    st = study.build(make(specs))
    assert not [m for m in st["moments"] if m["kind"] in ("mood shift", "strong emotion")]


def test_long_pause_within_one_speaker_is_a_moment_but_turn_taking_is_not():
    specs = steady(8)
    # gap before sentence 4 (same speaker) and a gap at a speaker change before sentence 7
    specs = [(s + (3 if i >= 4 else 0) + (3 if i >= 7 else 0), e + (3 if i >= 4 else 0) + (3 if i >= 7 else 0),
              "B" if i >= 7 else "A", en, emo, sc) for i, (s, e, _, en, emo, sc) in enumerate(specs)]
    a = make(specs, pauses=[pause(specs[3][1] + 0.1, specs[4][0] - 0.1), pause(specs[6][1] + 0.1, specs[7][0] - 0.1)])
    pauses = study.delivery_pauses(a)
    assert 4 in pauses and 7 not in pauses
    moments = [m for m in study.build(a)["moments"] if m["kind"] == "long pause"]
    assert len(moments) == 1 and moments[0]["sentence"] == 4


def test_moment_count_is_capped():
    specs = steady(30)
    specs = [(*sp[:3], 0.5, "angry" if i % 3 == 0 else "neutral", 0.95) for i, sp in enumerate(specs)]
    a = make(specs)
    # make neutral the usual emotion so every angry line is notable
    st = study.build(a)
    assert len(st["moments"]) <= 12
    times = [m["time"] for m in st["moments"]]
    assert times == sorted(times)


def test_sound_events_and_music_are_moments():
    sounds = {"events": [{"sound": "Laughter", "kind": "human", "start": 10.0, "end": 12.0, "confidence": 0.8}],
              "music": [{"start": 0.0, "end": 20.0, "mood": ["upbeat"], "under_speech": True}],
              "speech_music_overlap": 0.4, "pauses": []}
    st = study.build(make(steady(), sounds=sounds))
    kinds = {m["kind"] for m in st["moments"]}
    assert {"sound", "music"} <= kinds
    assert any("an upbeat mood" in t for t in st["techniques"])


# --------------------------------------------------------------------------- delivery


def test_delivery_pause_before_stressed_lines():
    specs = steady(8, gap=1.2)
    for i in (2, 4, 6):
        specs[i] = (*specs[i][:6], {"emphasis_idx": [1], "emphasis": ["w1"]})
    pauses = [pause(specs[i - 1][1] + 0.1, specs[i][0] - 0.1) for i in range(1, 8)]
    a = make(specs, pauses=pauses)
    p = study.delivery_profiles(a)[0]
    assert p["stressed_lines"] == 3 and p["pause_before_stressed"] == 3
    assert p["pauses"] == 7
    st = study.build(a)
    assert any("pauses before 3 of 3 stressed lines" in t for t in st["techniques"])


def test_pace_and_energy_styles():
    specs = steady(10)
    specs = [(*sp[:3], 0.2 if i % 2 else 0.8, "neutral", 0.9,
              {"prosody": {"syl_per_sec": 2.0 if i % 2 else 6.0}}) for i, sp in enumerate(specs)]
    p = study.delivery_profiles(make(specs))[0]
    assert p["pace_style"] == "varied"
    assert p["energy_style"] == "dynamic"


def test_monotone_and_even_energy_are_weak_spots():
    specs = [(*sp, {"pitch": "monotone"}) for sp in steady(8)]
    st = study.build(make(specs))
    assert any("monotone" in w for w in st["weak_spots"])
    assert any("energy hardly changes" in w for w in st["weak_spots"])


# --------------------------------------------------------------------------- sections


def test_sections_split_at_long_pauses():
    specs, t = [], 0.0
    for block in range(3):
        for _ in range(8):
            specs.append((t, t + 4.0, "A", 0.5, "neutral", 0.9))
            t += 4.3
        t += 5.0  # long break between blocks
    st = study.build(make(specs))
    secs = st["sections"]
    assert len(secs) == 3
    assert all("pause" in " ".join(s["starts_after"]) for s in secs[1:])


def test_short_recording_has_one_section():
    st = study.build(make(steady(6)))
    assert len(st["sections"]) == 1


# --------------------------------------------------------------------------- degenerate files


def test_no_speech():
    a = make([], duration=20.0)
    a["sounds"] = {"events": [], "music": [{"start": 0.0, "end": 20.0, "mood": ["calm"]}]}
    st = study.build(a)
    assert st["note"] and st["arc"] is None and st["delivery"] == []
    text = study_report(a, st)
    assert "no speech" in text and "music starts" in text


def test_too_few_sentences():
    a = make(steady(2))
    st = study.build(a)
    assert st["arc"] is None and st["sections"] == []
    assert len(st["delivery"]) == 1
    assert "too little" in study_report(a, st)


def test_report_is_shortened_with_path():
    a = make(steady(40))
    text = study_report(a, study.build(a), max_chars=500, full_path="X:/study.txt")
    assert len(text) < 600 and "X:/study.txt" in text
