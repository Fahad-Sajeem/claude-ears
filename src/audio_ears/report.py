"""Turn analysis results into short, readable text for Claude (and people)."""

from __future__ import annotations

import re
from collections import Counter

LANGUAGE_NAMES = {
    "en": "English", "ur": "Urdu", "hi": "Hindi", "ar": "Arabic", "es": "Spanish",
    "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese", "ru": "Russian",
    "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "tr": "Turkish", "bn": "Bengali",
    "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "id": "Indonesian", "nl": "Dutch",
}
PAUSE_LABEL = {"pause": "pause", "long": "long pause", "dead_air": "dead air",
               "sound": "no words, loud sound (applause, music or noise?)"}


def ts(seconds: float, precise: bool = True) -> str:
    """0:04.2 / 1:02:03.5"""
    seconds = max(0.0, float(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    sec = f"{s:04.1f}" if precise else f"{int(s):02d}"
    return f"{int(h)}:{int(m):02d}:{sec}" if h >= 1 else f"{int(m)}:{sec}"


def header(a: dict) -> str:
    lang = a.get("language")
    lang_text = (f"{LANGUAGE_NAMES.get(lang, lang)} ({round(100 * a['language_probability'])}%)"
                 if lang else "no speech found")
    n = len(a["speakers"])
    spk = f"{n} speaker{'s' if n != 1 else ''}"
    return (f"{lang_text} · {spk} · {ts(a['duration'], precise=False)} long · "
            f"{a['words']} words · {a['words_per_minute']} words/min")


def pause_summary(a: dict) -> str:
    c = Counter(p["kind"] for p in a["pauses"] if p["position"] == "middle")
    parts = [f"{c.get('pause', 0)} short (0.5–2 s)", f"{c.get('long', 0)} long (2–4 s)",
             f"{c.get('dead_air', 0)} dead air (4 s+)"]
    if c.get("sound"):
        parts.append(f"{c['sound']} break{'s' if c['sound'] != 1 else ''} with no words but loud sound "
                     "(applause, laughter, music or noise; 2 s+)")
    edges = [p for p in a["pauses"] if p["position"] != "middle"]
    edge_text = "".join(f"; {p['duration']:.1f} s silence at the {p['position']}" for p in edges)
    return "Pauses: " + ", ".join(parts) + edge_text


def speakers_line(a: dict) -> str:
    if not a["speakers"]:
        return "Speakers: none"
    return "Speakers: " + " · ".join(
        f"{s['speaker']} {s['share']}% ({s['talk_time']:.0f} s, {s['sentences']} sentences)"
        for s in a["speakers"])


def pause_positions(a: dict) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    """Attach each pause in the middle of the file to a sentence.

    Returns (before, inside): before[i] are pauses in the gap just before sentence i,
    inside[i] are pauses in the middle of sentence i. Speech detection and Whisper
    disagree on word edges by a few hundred ms, so a pause goes to the nearest gap.
    """
    sentences = a["sentences"]
    before: dict[int, list[dict]] = {}
    inside: dict[int, list[dict]] = {}
    if not sentences:
        return before, inside
    gaps = [(sentences[i - 1]["end"] + sentences[i]["start"]) / 2 for i in range(1, len(sentences))]
    for p in a["pauses"]:
        if p["position"] != "middle":
            continue
        mid = (p["start"] + p["end"]) / 2
        within = next((i for i, s in enumerate(sentences) if s["start"] < mid < s["end"]), None)
        if within is not None:  # a pause in the middle of a sentence
            inside.setdefault(within, []).append(p)
        elif gaps:
            idx = 1 + min(range(len(gaps)), key=lambda g: abs(gaps[g] - mid))
            before.setdefault(idx, []).append(p)
    return before, inside


def transcript_lines(a: dict, show_pauses: bool = True, show_tone: bool = True) -> list[str]:
    """One line per sentence; pauses ≥ 0.5 s shown between them."""
    sentences = a["sentences"]
    # Speech detection and Whisper disagree on word edges by a few hundred ms, so
    # each pause is attached to the nearest gap between two sentences.
    before: dict[int, list[dict]] = {}
    inside: dict[int, list[dict]] = {}
    marks_before: dict[int, list[str]] = {}
    marks_inside: dict[int, list[str]] = {}
    after_last: list[str] = []
    for start, end, text in _markers(a):
        if not sentences:
            after_last.append(text)
            continue
        within = next((i for i, s in enumerate(sentences) if s["start"] < start < s["end"]), None)
        if within is not None:
            marks_inside.setdefault(within, []).append(text)
        else:
            nxt = next((i for i, s in enumerate(sentences) if s["start"] >= start), None)
            if nxt is None:
                after_last.append(text)
            else:
                marks_before.setdefault(nxt, []).append(text)
    if show_pauses:
        before, inside = pause_positions(a)
    tones = a.get("tones") if show_tone else None
    lines: list[str] = []
    for i, s in enumerate(sentences):
        for p in sorted(before.get(i, []), key=lambda p: p["start"]):
            lines.append(f"   ({PAUSE_LABEL[p['kind']]} {p['duration']:.1f} s)")
        lines += [f"   {m}" for m in marks_before.get(i, [])]
        t = tones[i] if tones and i < len(tones) else None
        text = marked_text(s, t["emphasis_idx"]) if t else s["text"]
        if inside.get(i):
            text += "  (pause inside: " + ", ".join(f"{p['duration']:.1f} s" for p in inside[i]) + ")"
        lines.append(f"[{ts(s['start'])}–{ts(s['end'])}] {s['speaker']}: {text}")
        if t:
            lines.append("   → " + tone_line(t, s["speaker"]))
        lines += [f"   during: {m}" for m in marks_inside.get(i, [])]
    lines += [f"   {m}" for m in after_last]
    return lines


def marked_text(sentence: dict, emphasis_idx: list[int]) -> str:
    """Sentence text with *stressed* words marked."""
    if not emphasis_idx:
        return sentence["text"]
    words = []
    for i, w in enumerate(sentence["words"]):
        word = w["word"]
        if i in emphasis_idx:
            core = re.match(r"^(.*?)([.,!?;:…]*)$", word)
            word = f"*{core.group(1)}*{core.group(2)}"
        words.append(word)
    return re.sub(r"\s+([,.!?;:…%'])", r"\1", " ".join(words))


def _pct(x: float | None) -> str:
    return "?" if x is None else f"{x:.2f}"


def tone_line(t: dict, speaker: str) -> str:
    """e.g. 'calm · neutral 0.89 · energy low · positivity 0.50 · falling end · louder than A's usual'"""
    emo = t["emotion"] if t["emotion"] != "unclear" else "emotion unclear"
    parts = [t["tone"], f"{emo} {t['emotion_score']:.2f}" + ("" if t["emotion_reliable"] else " (short, low confidence)"),
             f"energy {level_word(t['energy'])}", f"positivity {_pct(t['positivity'])}"]
    if t["pitch"] != "normal":
        parts.append(f"{t['pitch']} pitch")
    if t["ending"] in ("rising", "falling"):
        parts.append(f"{t['ending']} end" + (" (question-like)" if t["ending"] == "rising" else ""))
    if t["vs_usual"]:
        parts.append(", ".join(t["vs_usual"]) + f" than {speaker}'s usual")
    if t.get("emotion_windows"):
        changes = " → ".join(f"{w['label']}" for w in t["emotion_windows"])
        parts.append(f"changes: {changes}")
    return " · ".join(parts)


def level_word(x: float | None) -> str:
    if x is None:
        return "unknown"
    return "high" if x >= 0.66 else "low" if x < 0.4 else "medium"


INLINE_MIN_CONF = 0.35  # sound events shown inside the transcript


def _event_name(ev: dict) -> str:
    return ev["sound"].split(",")[0].lower()


def music_line(m: dict) -> str:
    parts = [f"{ts(m['start'], False)}–{ts(m['end'], False)}", ", ".join(m["mood"])]
    if m.get("key"):
        parts.append(m["key"])
    if m.get("tempo_bpm"):
        parts.append(f"{m['tempo_bpm']:.0f} BPM ({m['pace']})")
    if m.get("instruments"):
        parts.append(", ".join(i.lower() for i in m["instruments"]))
    if m.get("styles"):
        parts.append("style: " + ", ".join(s.lower() for s in m["styles"]))
    if m.get("energy") and m["energy"] != "steady":
        parts.append(f"energy {m['energy']}")
    if m.get("under_speech"):
        parts.append("under speech")
    return " · ".join(parts)


def sounds_lines(s: dict) -> list[str]:
    """Summary of music, background and sound events."""
    if not s:
        return []
    out = []
    noise = s["noise"]
    bg = noise["verdict"] + (f" (signal-to-noise about {noise['snr_db']:.0f} dB)" if noise.get("snr_db") else "")
    out.append(f"Background: {bg}")
    if s["music"]:
        under = f", {round(100 * s['speech_music_overlap'])}% of the speech has music under it" \
            if s["speech_music_overlap"] else ""
        out.append(f"Music: {ts(s['music_time'], False)} in total{under}")
        out += ["  " + music_line(m) for m in s["music"]]
        if s.get("use_clean_voice"):
            out.append("  (voice was separated from the music, so the transcript and tone use the clean voice)")
        b = s["balance"]
        if b.get("median_gap_db") is not None:
            verdict = ("well balanced" if b["median_gap_db"] >= 12 else
                       "music a bit loud" if b["median_gap_db"] >= 6 else "music too loud for the voice")
            line = f"Voice vs music: voice {b['median_gap_db']:.0f} dB above the music on average ({verdict})"
            if b["problems"]:
                spots = "; ".join(f"{ts(p['start'], False)}–{ts(p['end'], False)} {p['severity']} "
                                  f"({p['min_gap_db']:.0f} dB)" for p in b["problems"][:6])
                line += f". Problem spots: {spots}"
            out.append(line)
    else:
        out.append("Music: none")
    if s["events"]:
        groups: dict[str, list[dict]] = {}
        for ev in s["events"]:
            groups.setdefault(_event_name(ev), []).append(ev)
        items = []
        for name, evs in sorted(groups.items(), key=lambda kv: kv[1][0]["start"]):
            times = ", ".join(ts(e["start"], False) for e in evs[:5]) + (" …" if len(evs) > 5 else "")
            count = f" ×{len(evs)}" if len(evs) > 1 else ""
            items.append(f"{name}{count} ({times})")
        out.append("Sounds: " + " · ".join(items))
    else:
        out.append("Sounds: nothing notable besides speech" + (" and music" if s["music"] else ""))
    return out


def _markers(a: dict) -> list[tuple[float, float, str]]:
    """(start, end, text) for music and sound events to show inside the transcript."""
    s = a.get("sounds")
    if not s:
        return []
    marks = []
    for m in s["music"]:
        marks.append((m["start"], m["start"] + 0.01, f"♪ music starts: {', '.join(m['mood'])}"
                      + (f", {', '.join(i.lower() for i in m['instruments'][:2])}" if m["instruments"] else "")))
        marks.append((m["end"] - 0.01, m["end"], "♪ music ends"))
    for ev in s["events"]:
        if ev["confidence"] >= INLINE_MIN_CONF:
            marks.append((ev["start"], ev["end"], f"[{_event_name(ev)} {ts(ev['start'], False)}–{ts(ev['end'], False)}]"))
    return sorted(marks)


def tone_timeline(a: dict, max_chars: int | None = None) -> str:
    """Compact tone view: speaker profiles, then one line per sentence."""
    if not a.get("tones"):
        return "No speech was detected in this file."
    lines = ["How each speaker sounds:"] + ["  " + l for l in profile_lines(a)] + [""]
    used = sum(len(l) + 1 for l in lines)
    for s, t in zip(a["sentences"], a["tones"]):
        text = marked_text(s, t["emphasis_idx"])
        text = text if len(text) <= 70 else text[:67] + "…"
        line = f"[{ts(s['start'])}] {s['speaker']}: {tone_line(t, s['speaker'])}\n      \"{text}\""
        if max_chars and used + len(line) > max_chars:
            lines.append("[…shortened]")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def profile_lines(a: dict) -> list[str]:
    out = []
    for p in a.get("profiles", []):
        emos = ", ".join(f"{e['emotion']} {e['share']}%" for e in p["main_emotions"])
        pitch = f"{p['pitch_hz']:.0f} Hz" if p["pitch_hz"] else "pitch ?"
        out.append(f"{p['speaker']}: mostly {emos} · energy {level_word(p['energy'])} · "
                   f"positivity {_pct(p['positivity'])} · {pitch}, {p['pitch_style'] or '?'} · "
                   f"{p['speed_syl_per_sec']:.1f} syllables/s")
    return out


def transcript_text(a: dict, max_chars: int | None = None, show_tone: bool = True) -> tuple[str, bool]:
    """Full transcript text, cut at max_chars. Returns (text, was_cut)."""
    lines = transcript_lines(a, show_tone=show_tone)
    if max_chars is None:
        return "\n".join(lines), False
    out, used = [], 0
    for line in lines:
        if used + len(line) + 1 > max_chars:
            return "\n".join(out), True
        out.append(line)
        used += len(line) + 1
    return "\n".join(out), False


def plain_transcript(a: dict) -> str:
    """Transcript without timestamps, for reading or saving."""
    out, last = [], None
    for s in a["sentences"]:
        if s["speaker"] != last:
            out.append(f"\n{s['speaker']}: {s['text']}")
            last = s["speaker"]
        else:
            out[-1] += " " + s["text"]
    return "\n".join(x.strip() for x in out).strip()


def understanding_report(a: dict, max_chars: int = 12_000, full_path: str | None = None) -> str:
    """The step-2 understanding report: overview, speakers, pauses, timed transcript."""
    parts = [header(a), speakers_line(a), pause_summary(a)]
    if a.get("untranscribed"):
        spans = ", ".join(f"{ts(m['start'], False)}–{ts(m['end'], False)}" for m in a["untranscribed"][:8])
        parts.append(f"Unclear: voice-like sound with no recognizable words at {spans} "
                     "(mumbling, singing, another language or noise)")
    if a.get("sounds"):
        parts += [""] + sounds_lines(a["sounds"])
    if a.get("profiles"):
        parts += ["", "How each speaker sounds:"] + ["  " + l for l in profile_lines(a)]
        parts += ["", "Tone per sentence (from the voice only; *word* = stressed). "
                      "Energy: calm→intense; positivity 0 = unpleasant, 1 = pleasant."]
    parts.append("")
    if not a["sentences"]:
        parts.append("No speech was detected in this file.")
        return "\n".join(parts)
    body, cut = transcript_text(a, max_chars=max_chars)
    parts.append(body)
    if cut:
        more = f" Full transcript: {full_path}" if full_path else ""
        parts.append(f"\n[…transcript shortened to fit.{more}]")
    return "\n".join(parts)


SPARK = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float | None]) -> str:
    """Energy on an absolute 0–1 scale, one block per part; · where nobody speaks."""
    return "".join("·" if v is None else SPARK[min(7, int(v * 8))] for v in values)


def _speaker_delivery_line(p: dict, sentences: list[dict]) -> list[str]:
    share = f" ({p['share']}% of talk)" if p.get("share") is not None else ""
    pace = f"{p['words_per_min']} words/min"
    if p["pace_style"]:
        pace += f", {p['pace_style']} pace"
    if p["pauses"]:
        pauses = (f"{p['pauses']} pause{'s' if p['pauses'] != 1 else ''} while talking ({p['pauses_per_min']}/min, average "
                  f"{p['pause_avg']:.1f} s, longest {p['pause_longest']:.1f} s)")
    else:
        pauses = "no pauses while talking"
    stress = f"stresses {p['emphasis_per_100_words']:.1f} words per 100"
    if p["pause_before_stressed"]:
        stress += f"; pauses before {p['pause_before_stressed']} of {p['stressed_lines']} stressed lines"
    pitch = f"{p['pitch_style'] or '?'} pitch" + (f" ({p['pitch_hz']:.0f} Hz)" if p.get("pitch_hz") else "")
    energy = f"energy {level_word(p['energy'])}"
    if p["energy_range"]:
        style = f", {p['energy_style']}" if p["energy_style"] else ""
        energy += f"{style} ({p['energy_range'][0]:.2f}–{p['energy_range'][1]:.2f})"
    endings = (f"{round(100 * p['falling_share'])}% falling (sure) / {round(100 * p['rising_share'])}% "
               "rising (question-like) endings · ") if p["falling_share"] or p["rising_share"] else ""
    emos = ", ".join(f"{e['emotion']} {e['share']}%" for e in p["main_emotions"])
    lines = [f"{p['speaker']}{share}: {pace} · {pauses}",
             f"   {stress} · {pitch} · {energy}",
             f"   {endings}{p['words_per_sentence']:.0f} words per sentence"
             + (f" · mostly {emos}" if emos else "")]
    return lines


def study_report(a: dict, st: dict, max_chars: int | None = 12_000, full_path: str | None = None) -> str:
    """The study report: emotional arc, key moments, delivery per speaker, sections, techniques."""
    lines = ["Study report · " + (header(a) if a.get("sentences") else
                                  f"{ts(a['duration'], precise=False)} long · no speech")]
    if st.get("note"):
        lines += ["", st["note"]]
    arc = st.get("arc")
    if arc:
        parts = arc["parts"]
        lines += ["", f"Emotional arc: energy {arc['energy_shape']}; mood {arc['positivity_shape']}.",
                  f"  energy {sparkline([p['energy'] for p in parts])}  "
                  f"({ts(parts[0]['start'], False)} → {ts(parts[-1]['end'], False)}, low ▁ … █ high)"]
        for p in parts:
            spk = ", ".join(p["speakers"]) or "no speech"
            lines.append(f"  {ts(p['start'], False)}–{ts(p['end'], False)}  {p['tone'] or '-'} · "
                         f"mostly {p['emotion'] or '?'} · energy {_pct(p['energy'])} · "
                         f"positivity {_pct(p['positivity'])} · {spk}")
        if arc["turns"]:
            lines.append("  Turning points: " + "; ".join(
                f"{ts(t['time'], False)} {t['what']}" for t in arc["turns"]))
        else:
            lines.append("  No clear turning points: the tone stays fairly even.")
    lines += ["", "Key moments:"]
    if st["moments"]:
        lines += [f"  {ts(m['time'], False)}  {m['kind']}: {m['text']}" for m in st["moments"]]
    else:
        lines.append("  none stand out (no clear peaks, mood shifts, long pauses or sound events)")
    if st["delivery"]:
        lines += ["", "How each speaker delivers:"]
        for p in st["delivery"]:
            lines += ["  " + l for l in _speaker_delivery_line(p, a["sentences"])]
    if st["sections"]:
        lines += ["", "Sections (split at pauses, music, a new speaker or a lasting change in energy; "
                      "name them from the transcript):"]
        for n, s in enumerate(st["sections"], 1):
            spk = ", ".join(f"{x['speaker']} {x['share']}%" for x in s["speakers"])
            why = f" · after {', '.join(s['starts_after'])}" if s["starts_after"] else ""
            lines.append(f"  {n}. {ts(s['start'], False)}–{ts(s['end'], False)} · {spk} · {s['tone']} · "
                         f"energy {_pct(s['energy'])} · {s['words_per_min']} words/min{why}")
            lines.append(f"     starts: \"{s['first_line']}\"")
    if st["techniques"]:
        lines += ["", "What the delivery does (measured):"] + [f"  - {t}" for t in st["techniques"]]
    if st["weak_spots"]:
        lines += ["", "Weak spots:"] + [f"  - {t}" for t in st["weak_spots"]]
    if st["delivery"]:
        lines += ["", "Tone comes from the voice only; read it with the words (understand_audio has the "
                      "full transcript with tone per sentence)."]
    text = "\n".join(lines)
    if max_chars and len(text) > max_chars:
        more = f" Full report: {full_path}" if full_path else ""
        text = text[:max_chars].rsplit("\n", 1)[0] + f"\n[…shortened to fit.{more}]"
    return text


SEVERITY_TITLE = {"must": "Must fix", "should": "Should fix", "nice": "Nice to fix"}


def _issue_line(i: dict) -> str:
    when = ""
    if i.get("time") is not None:
        when = ts(i["time"]) + (f"–{ts(i['end'])}" if i.get("end") and i["end"] - i["time"] >= 0.3 else "") + "  "
    line = f"  - {when}[{i['check']}] {i['text']}"
    if i.get("context"):
        line += f"\n      script: \"…{i['context']}…\""
    return line


def singing_lines(s: dict) -> list[str]:
    if s.get("style") is None:
        return [f"Singing: {s.get('pitch_note', 'no singing found')}"]
    why = f" (auto: {', '.join(s['style_reasons'])})" if s.get("style_reasons") else ""
    key = s.get("key")
    key_txt = f"key {key} (from {s['key_source']})" if key else "key unclear"
    tune = s.get("tuning_cents") or 0
    ref = f" · song tuned {abs(tune)} cents {'high' if tune > 0 else 'low'}" if abs(tune) >= 10 else ""
    out = [f"Singing: treated as {s['style_label']}{why} · {key_txt}{ref}"]
    parts = []
    if s.get("held_notes"):
        parts.append(f"{round(100 * s['in_tune_share'])}% of {s['held_notes']} held notes in tune")
    elif s.get("pitch_note"):
        parts.append(s["pitch_note"])
    if s.get("tempo_bpm") and s.get("steady_beat"):
        t = f"{s['tempo_bpm']:.0f} BPM"
        if s.get("behind_beat_ms") is not None:
            b = s["behind_beat_ms"]
            t += f", voice {abs(b)} ms {'behind' if b > 0 else 'ahead of'} the beat on average" if abs(b) >= 10 \
                else ", voice right on the beat"
        if s.get("stretches_off_beat"):
            n = s["stretches_off_beat"]
            t += f", {n} stretch{'es' if n != 1 else ''} off the beat"
        parts.append("Timing: " + t)
    elif s.get("timing_note"):
        parts.append(s["timing_note"])
    if s.get("vocal_over_backing_db") is not None:
        g = s["vocal_over_backing_db"]
        parts.append(f"vocal {abs(g):.0f} dB {'above' if g >= 0 else 'below'} the music")
    if parts:
        out.append(" · ".join(parts))
    return out


def validation_report(a: dict, r: dict, max_chars: int | None = 12_000, full_path: str | None = None) -> str:
    """Score, verdict and a must / should / nice to fix list, then the measurements."""
    lines = [f"Validation: {r['score']}/100 · {r['verdict']} · "
             + (header(a) if a.get("sentences") else f"{ts(a['duration'], precise=False)} long · no speech")]
    m = r.get("script")
    if m:
        n = len(m["differences"])
        what = "Lyrics" if r.get("mode") == "singing" else "Script"
        lines.append(f"{what} match: {round(100 * m['accuracy'])}% of {m['script_words']} words "
                     f"({n} difference{'s' if n != 1 else ''})")
    elif not r["has_script"]:
        lines.append("No script given: checked delivery and sound only (give a script to check the words).")
    nat = r.get("naturalness") or {}
    lv = r["loudness"]
    from .validate import naturalness_word
    sing = r.get("singing")
    if sing:
        lines += singing_lines(sing)
    first = "" if sing else (f"Naturalness: {nat.get('mos') if nat.get('mos') is not None else '?'} of 5 "
                             f"({naturalness_word(nat.get('mos'))}) · ")
    lines.append(first + "Loudness: "
                 + (f"{lv['lufs']:.1f} LUFS" if lv["lufs"] is not None else "?")
                 + f", peak {lv['true_peak_db']:.1f} dBTP (target {lv['target']}: {lv['target_lufs']:.0f} LUFS) · "
                 f"Background: {(r.get('noise') or {}).get('verdict', 'unknown')}")
    if r.get("readings"):
        heard = "; ".join(f"{x['script']} → \"{x['heard_as']}\"" for x in r["readings"][:12])
        lines.append(f"Numbers and acronyms as spoken: {heard}")
    p = r.get("pronunciation")
    if p and p.get("words_checked"):
        line = (f"Pronunciation: {round(100 * p['score'])}% word score over {p['words_checked']} words "
                f"(American English reference, accents accepted)")
        if p["flagged"]:
            line += f" · {p['flagged']} word{'s' if p['flagged'] != 1 else ''} sounded off"
        if p["not_checked"]:
            names = ", ".join(p["not_checked"][:8]) + (" …" if len(p["not_checked"]) > 8 else "")
            line += f" · not in the dictionary, not checked: {names}"
        lines.append(line)
    for sev in ("must", "should", "nice"):
        items = [i for i in r["issues"] if i["severity"] == sev]
        if items:
            lines += ["", f"{SEVERITY_TITLE[sev]} ({len(items)}):"] + [_issue_line(i) for i in items]
    if not r["issues"]:
        lines += ["", "No problems found."]
    notes = []
    if sing:
        notes.append("Singing checks assume Western 12-note music and one lead voice; harmonies, and "
                     "raga or maqam scales, can be misread. Thresholds follow common practice and "
                     "haven't been tuned on real songs yet.")
    if r["has_script"]:
        notes.append("Words come from a transcriber, which can mishear: where a difference is marked as "
                     "unclear audio, listen before re-recording.")
    if any(i["check"] == "pronunciation" for i in r["issues"]):
        notes.append("Sounds are written in IPA. The sound recognizer can mishear too, and a word in the "
                     "dictionary with two pronunciations (read, live) is accepted either way.")
    lines += [""] + notes if notes else []
    text = "\n".join(lines)
    if max_chars and len(text) > max_chars:
        more = f" Full report: {full_path}" if full_path else ""
        text = text[:max_chars].rsplit("\n", 1)[0] + f"\n[…shortened to fit.{more}]"
    return text
