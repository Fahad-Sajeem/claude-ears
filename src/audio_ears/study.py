"""Study report: how a recording unfolds and how its speakers deliver it.

Everything here is computed from the tone analysis (no extra AI models), so it is
fast and works in any language. It only states what it can measure: turning points
must clear both the file's own spread and a minimum absolute change, so a flat
recording is reported as steady instead of getting an invented story.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .report import pause_positions, ts

MIN_SENTENCES = 4  # fewer than this: no arc or sections, just a short note
ARC_PART = 20.0  # seconds of speech per part of the arc
ARC_MAX_PARTS = 8
MIN_CHANGE = 0.08  # smallest energy/positivity change (0–1 scale) worth calling a trend
TURN_CHANGE = 0.12  # change between neighbouring parts that counts as a turning point
PEAK_MIN = 0.10  # an energy peak must stand this far above the file's median
STRONG_EMOTION = 0.70  # a non-neutral emotion this sure is a key moment
SHIFT_EMOTION = 0.60
DRAMATIC_PAUSE = 1.5  # seconds
DELIVERY_PAUSE = 0.5
SECTION_TARGET = 60.0  # seconds per section, roughly
SECTION_MIN = 15.0
SECTION_MAX = 10
STRONG_BREAK = 2.0  # e.g. a 4 s pause, or music starting in a 2 s pause
QUIET_EMOTIONS = {"neutral", "unclear"}


# --------------------------------------------------------------------------- helpers


def _wmean(values, weights) -> float | None:
    pairs = [(v, w) for v, w in zip(values, weights) if v is not None and w > 0]
    if not pairs:
        return None
    v, w = zip(*pairs)
    return round(float(np.average(v, weights=w)), 2)


def _dur(s: dict) -> float:
    return max(0.05, s["end"] - s["start"])


def _quote(text: str, n: int = 70) -> str:
    text = text.strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _times(items, n: int = 4) -> str:
    """'0:42, 1:15, 2:03 …' from start times."""
    items = list(items)
    out = ", ".join(ts(t, precise=False) for t in items[:n])
    return out + (" …" if len(items) > n else "")


def emotion_spans(s: dict, t: dict) -> list[tuple[float, str, float]]:
    """(seconds, emotion, confidence) inside one sentence; long sentences use their windows."""
    if t.get("emotion_windows"):
        return [(w["end"] - w["start"], w["label"], w.get("score", 0.0)) for w in t["emotion_windows"]]
    return [(_dur(s), t["emotion"], t["emotion_score"])]


def delivery_pauses(a: dict) -> dict[int, list[dict]]:
    """Pauses a speaker makes while talking: inside a sentence, or between two of their own
    sentences. A gap where the speaker changes is turn-taking, not a delivery pause."""
    before, inside = pause_positions(a)
    sents = a["sentences"]
    out: dict[int, list[dict]] = {}
    # a break filled with applause or music is not the speaker pausing
    before = {i: [p for p in ps if p["kind"] != "sound"] for i, ps in before.items()}
    inside = {i: [p for p in ps if p["kind"] != "sound"] for i, ps in inside.items()}
    for i, ps in before.items():
        if i > 0 and sents[i - 1]["speaker"] == sents[i]["speaker"]:
            out.setdefault(i, []).extend(ps)
    for i, ps in inside.items():
        out.setdefault(i, []).extend(ps)
    return out


def _paused_before(pauses: dict[int, list[dict]], sents: list[dict], i: int) -> bool:
    """Did the speaker pause (≥ 0.5 s) right before sentence i?"""
    return any(p["duration"] >= DELIVERY_PAUSE and p["end"] <= sents[i]["start"] + 0.3
               for p in pauses.get(i, []))


def _stressed(t: dict) -> bool:
    return bool(t["emphasis_idx"]) or bool({"louder", "higher"} & set(t["vs_usual"]))


# --------------------------------------------------------------------------- emotional arc


def arc_parts(a: dict) -> list[dict]:
    """The speech split into equal stretches of time, each with its average tone."""
    sents, tones = a["sentences"], a["tones"]
    t0, t1 = sents[0]["start"], sents[-1]["end"]
    span = max(0.1, t1 - t0)
    n = int(np.clip(round(span / ARC_PART), 1, ARC_MAX_PARTS))
    n = min(n, max(1, len(sents) // 2))
    edges = np.linspace(t0, t1, n + 1)
    parts = []
    for k in range(n):
        lo, hi = edges[k], edges[k + 1]
        w, energy, pos = [], [], []
        emo, tone_t, spk = Counter(), Counter(), Counter()
        for s, t in zip(sents, tones):
            ov = min(hi, s["end"]) - max(lo, s["start"])
            if ov <= 0:
                continue
            w.append(ov)
            energy.append(t["energy"])
            pos.append(t["positivity"])
            tone_t[t["tone"]] += ov
            spk[s["speaker"]] += ov
            scale = ov / _dur(s)
            for secs, label, _ in emotion_spans(s, t):
                if label != "unclear":
                    emo[label] += secs * scale
        talk = sum(w)
        parts.append({
            "start": round(float(lo), 2), "end": round(float(hi), 2),
            "energy": _wmean(energy, w), "positivity": _wmean(pos, w),
            "emotion": emo.most_common(1)[0][0] if emo else None,
            "tone": tone_t.most_common(1)[0][0] if tone_t else None,
            "speakers": [s for s, _ in spk.most_common()],
            "speech_share": round(talk / max(0.1, hi - lo), 2),
        })
    return parts


def _shape(values: list[float | None], up: str, down: str, peak: str, dip: str) -> str:
    """Describe the overall direction of a short series on a 0–1 scale."""
    v = [x for x in values if x is not None]
    if len(v) < 2 or max(v) - min(v) < MIN_CHANGE:
        return "steady"
    third = max(1, len(v) // 3)
    first, last = float(np.mean(v[:third])), float(np.mean(v[-third:]))
    middle = v[third:-third] if len(v) > 2 * third else []
    if middle:
        top, bottom = max(middle), min(middle)
        if top - max(first, last) >= MIN_CHANGE and abs(first - last) < MIN_CHANGE:
            return peak
        if min(first, last) - bottom >= MIN_CHANGE and abs(first - last) < MIN_CHANGE:
            return dip
    if last - first >= MIN_CHANGE:
        return up
    if first - last >= MIN_CHANGE:
        return down
    return "steady"


def emotional_arc(a: dict) -> dict:
    parts = arc_parts(a)
    energies = [p["energy"] for p in parts]
    positivity = [p["positivity"] for p in parts]
    turns = []
    for prev, cur in zip(parts, parts[1:]):
        if prev["energy"] is None or cur["energy"] is None:
            continue
        d = cur["energy"] - prev["energy"]
        if abs(d) >= TURN_CHANGE:
            turns.append({"time": cur["start"], "change": round(d, 2),
                          "what": "energy rises" if d > 0 else "energy drops"})
        if (prev["emotion"] and cur["emotion"] and prev["emotion"] != cur["emotion"]
                and not {prev["emotion"], cur["emotion"]} <= QUIET_EMOTIONS):
            turns.append({"time": cur["start"], "change": None,
                          "what": f"mood turns {prev['emotion']} → {cur['emotion']}"})
    e = [x for x in energies if x is not None]
    return {
        "parts": parts,
        "energy_shape": _shape(energies, "builds up", "winds down", "rises then falls",
                               "dips then recovers"),
        "positivity_shape": _shape(positivity, "grows more positive", "grows more negative",
                                   "most positive in the middle", "most negative in the middle"),
        "energy_range": [min(e), max(e)] if e else None,
        "turns": turns,
    }


# --------------------------------------------------------------------------- key moments


def _smoothed_energy(a: dict) -> list[float]:
    """Each sentence's energy averaged with its neighbours (weighted by length)."""
    sents, tones = a["sentences"], a["tones"]
    out = []
    for i in range(len(sents)):
        idx = range(max(0, i - 1), min(len(sents), i + 2))
        out.append(_wmean([tones[j]["energy"] for j in idx],
                          [_dur(sents[j]) * (2 if j == i else 1) for j in idx]) or 0.0)
    return out


def key_moments(a: dict) -> list[dict]:
    """The moments worth knowing about, ranked, then listed in time order."""
    sents, tones = a["sentences"], a["tones"]
    cands: list[dict] = []

    def add(time, kind, score, text, i=None):
        cands.append({"time": round(float(time), 2), "kind": kind, "score": round(float(score), 2),
                      "text": text, "sentence": i})

    if len(sents) >= MIN_SENTENCES:
        sm = _smoothed_energy(a)
        med, sd = float(np.median(sm)), float(np.std(sm))
        need = max(PEAK_MIN, 1.5 * sd)
        hi = int(np.argmax(sm))
        if sm[hi] - med >= need:
            add(sents[hi]["start"], "energy peak", 0.6 + sm[hi] - med,
                f"most intense stretch ({tones[hi]['tone']}): \"{_quote(sents[hi]['text'])}\"", hi)
        lo = int(np.argmin(sm))
        if med - sm[lo] >= need:
            add(sents[lo]["start"], "calmest point", 0.5 + med - sm[lo],
                f"calmest stretch ({tones[lo]['tone']}): \"{_quote(sents[lo]['text'])}\"", lo)

    # Judged per speaker: two people who simply sound different are not a mood shift,
    # and a speaker who is happy throughout has no "happy moment".
    usual = {p["speaker"]: p["main_emotions"][0]["emotion"] for p in a.get("profiles", [])
             if p.get("main_emotions")}
    prev: dict[str, str] = {}  # each speaker's last reliable emotion
    for i, (s, t) in enumerate(zip(sents, tones)):
        spk, emo = s["speaker"], t["emotion"]
        reliable = t["emotion_reliable"] and emo != "unclear"
        if reliable and emo != "neutral" and emo != usual.get(spk):
            before = prev.get(spk)
            who = f"{spk} " if len(usual) > 1 else ""
            if before and before != emo and t["emotion_score"] >= SHIFT_EMOTION:
                add(s["start"], "mood shift", 0.5 + t["emotion_score"] / 2,
                    f"{who}{before} → {emo} ({t['emotion_score']:.2f}): \"{_quote(s['text'])}\"", i)
            elif t["emotion_score"] >= STRONG_EMOTION:
                add(s["start"], "strong emotion", t["emotion_score"],
                    f"{who}clearly {emo} ({t['emotion_score']:.2f}): \"{_quote(s['text'])}\"", i)
        if reliable:
            prev[spk] = emo
        changes = [n for n in t["vs_usual"] if n in ("louder", "higher", "faster")]
        if len(changes) >= 2:
            add(s["start"], "voice lifts", 0.55 + 0.05 * len(changes),
                f"{' and '.join(changes)} than usual: \"{_quote(s['text'])}\"", i)

    for i, ps in delivery_pauses(a).items():
        for p in ps:
            if p["duration"] >= DRAMATIC_PAUSE:
                where = "inside" if sents[i]["start"] < p["start"] < sents[i]["end"] else "before"
                add(p["start"], "long pause", min(1.0, 0.4 + p["duration"] / 5),
                    f"{p['duration']:.1f} s pause {where} \"{_quote(sents[i]['text'])}\"", i)

    before_all, _ = pause_positions(a)
    for i, ps in before_all.items():
        for p in ps:
            if p["kind"] == "sound":
                add(p["start"], "sound break", min(1.0, 0.45 + p["duration"] / 10),
                    f"{p['duration']:.1f} s with no words but loud sound (applause, laughter, music or noise?) "
                    f"before \"{_quote(sents[i]['text'])}\"", i)

    s = a.get("sounds") or {}
    for ev in s.get("events", []):
        if ev["confidence"] >= 0.35:
            add(ev["start"], "sound", 0.3 + ev["confidence"] / 2,
                f"{ev['sound'].split(',')[0].lower()} ({ev['end'] - ev['start']:.1f} s)")
    for m in s.get("music", []):
        add(m["start"], "music", 0.55, f"music starts ({', '.join(m['mood'][:2]) or 'music'})")
        if m["end"] < a["duration"] - 1:
            add(m["end"], "music", 0.45, "music ends")

    limit = int(np.clip(round(a["duration"] / 30) + 3, 3, 12))
    chosen: list[dict] = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        if any(abs(c["time"] - k["time"]) < 1.5 and c["kind"] == k["kind"] for k in chosen):
            continue
        if c["sentence"] is not None and any(c["sentence"] == k["sentence"] for k in chosen):
            continue
        chosen.append(c)
        if len(chosen) >= limit:
            break
    return sorted(chosen, key=lambda c: c["time"])


# --------------------------------------------------------------------------- delivery


def _cv(x: list[float]) -> float | None:
    if len(x) < 3 or np.mean(x) <= 0:
        return None
    return round(float(np.std(x) / np.mean(x)), 2)


def delivery_profiles(a: dict) -> list[dict]:
    """How each speaker talks: pace, pauses, emphasis, pitch, energy, endings, emotions."""
    sents, tones = a["sentences"], a["tones"]
    pauses = delivery_pauses(a)
    tone_profiles = {p["speaker"]: p for p in a.get("profiles", [])}
    share = {s["speaker"]: s for s in a.get("speakers", [])}
    out = []
    for spk in [s["speaker"] for s in a.get("speakers", [])] or sorted({s["speaker"] for s in sents}):
        idx = [i for i, s in enumerate(sents) if s["speaker"] == spk]
        if not idx:
            continue
        talk = sum(_dur(sents[i]) for i in idx)
        words = sum(len(sents[i]["words"]) for i in idx)
        speeds = [tones[i]["prosody"]["syl_per_sec"] for i in idx if _dur(sents[i]) >= 1.5]
        ps = [p for i in idx for p in pauses.get(i, [])]
        energies = [tones[i]["energy"] for i in idx if tones[i]["energy"] is not None]
        endings = Counter(tones[i]["ending"] for i in idx)
        known = sum(v for k, v in endings.items() if k != "unknown") or 1
        stressed = [i for i in idx if _stressed(tones[i])]
        paused_stress = [i for i in stressed if _paused_before(pauses, sents, i)]
        pitch = Counter(tones[i]["pitch"] for i in idx)
        cv = _cv(speeds)
        sd = float(np.std(energies)) if len(energies) >= 3 else None
        base = tone_profiles.get(spk, {})
        out.append({
            "speaker": spk,
            "share": share.get(spk, {}).get("share"),
            "talk_time": round(talk, 1),
            "sentences": len(idx),
            "words_per_min": round(60 * words / talk) if talk else 0,
            "words_per_sentence": round(words / len(idx), 1),
            "syl_per_sec": base.get("speed_syl_per_sec"),
            "pace_variation": cv,
            "pace_style": None if cv is None else "steady" if cv < 0.15 else "varied" if cv > 0.3
            else "some variation",
            "fastest": max(idx, key=lambda i: tones[i]["prosody"]["syl_per_sec"]) if speeds else None,
            "slowest": min(idx, key=lambda i: tones[i]["prosody"]["syl_per_sec"]) if speeds else None,
            "pauses": len(ps),
            "pauses_per_min": round(60 * len(ps) / talk, 1) if talk else 0.0,
            "pause_avg": round(float(np.mean([p["duration"] for p in ps])), 1) if ps else None,
            "pause_longest": max((p["duration"] for p in ps), default=None),
            "emphasis_per_100_words": round(100 * sum(len(tones[i]["emphasis_idx"]) for i in idx) / words, 1)
            if words else 0.0,
            "stressed_lines": len(stressed),
            "pause_before_stressed": len(paused_stress),
            "pitch_style": base.get("pitch_style"),
            "pitch_hz": base.get("pitch_hz"),
            "expressive_share": round(pitch["expressive"] / len(idx), 2),
            "monotone_share": round(pitch["monotone"] / len(idx), 2),
            "energy": base.get("energy"),
            "energy_range": [min(energies), max(energies)] if energies else None,
            "energy_style": None if sd is None else "dynamic" if sd >= 0.12 else "even" if sd < 0.06
            else "some range",
            "positivity": base.get("positivity"),
            "rising_share": round(endings["rising"] / known, 2),
            "falling_share": round(endings["falling"] / known, 2),
            "main_emotions": base.get("main_emotions", []),
        })
    return out


# --------------------------------------------------------------------------- sections


def _boundary_scores(a: dict) -> list[tuple[float, list[str]]]:
    """score and reasons for a section break just before each sentence (index 0 unused)."""
    sents, tones = a["sentences"], a["tones"]
    music = (a.get("sounds") or {}).get("music", [])
    edges = [(m["start"], "music starts") for m in music] + [(m["end"], "music ends") for m in music]
    out: list[tuple[float, list[str]]] = [(0.0, [])]
    for i in range(1, len(sents)):
        score, why = 0.0, []
        gap = sents[i]["start"] - sents[i - 1]["end"]
        if gap >= 1.0:
            score += min(2.0, gap / 2)
            filled = any(p["kind"] == "sound" and p["start"] < sents[i]["start"] and p["end"] > sents[i - 1]["end"]
                         for p in a["pauses"])
            why.append(f"{gap:.1f} s of loud sound, no words" if filled else f"{gap:.1f} s pause")
        for t, label in edges:
            if sents[i - 1]["end"] - 1.0 <= t <= sents[i]["start"] + 1.0:
                score += 1.0
                why.append(label)
                break
        if sents[i]["speaker"] != sents[i - 1]["speaker"]:
            run = 0.0
            for j in range(i, len(sents)):
                if sents[j]["speaker"] != sents[i]["speaker"]:
                    break
                run += _dur(sents[j])
            if run >= 15.0:
                score += 0.7
                why.append(f"{sents[i]['speaker']} takes over")
        prev = [tones[j]["energy"] for j in range(max(0, i - 3), i)]
        nxt = [tones[j]["energy"] for j in range(i, min(len(sents), i + 3))]
        if len(prev) >= 2 and len(nxt) >= 2:
            d = float(np.mean(nxt) - np.mean(prev))
            if abs(d) >= 0.1:
                score += min(1.0, abs(d) / 0.2)
                why.append("energy rises" if d > 0 else "energy drops")
        out.append((score, why))
    return out


def sections(a: dict) -> list[dict]:
    """Split the speech at its clearest breaks (pauses, music, a new speaker taking over,
    a lasting change in energy). Topic names are left to the reader of the transcript."""
    sents, tones = a["sentences"], a["tones"]
    span = sents[-1]["end"] - sents[0]["start"]
    k = 1 if span < 45 else int(np.clip(round(span / SECTION_TARGET), 2, SECTION_MAX))
    scores = _boundary_scores(a)
    min_len = max(SECTION_MIN, span / (2 * k))
    cuts: list[int] = []
    for i in sorted(range(1, len(sents)), key=lambda i: -scores[i][0]):
        score = scores[i][0]
        # aim for about one section a minute, but a very clear break always splits
        if score < 0.5 or (len(cuts) >= k - 1 and score < STRONG_BREAK) or len(cuts) >= SECTION_MAX - 1:
            break
        t = sents[i]["start"]
        bounds = [sents[0]["start"]] + [sents[c]["start"] for c in cuts] + [sents[-1]["end"]]
        if all(abs(t - b) >= min_len for b in bounds):
            cuts.append(i)
    cuts.sort()
    out = []
    for n, (lo, hi) in enumerate(zip([0] + cuts, cuts + [len(sents)])):
        idx = range(lo, hi)
        w = [_dur(sents[i]) for i in idx]
        spk = Counter()
        tone_t = Counter()
        for i in idx:
            spk[sents[i]["speaker"]] += _dur(sents[i])
            tone_t[tones[i]["tone"]] += _dur(sents[i])
        talk = sum(w)
        words = sum(len(sents[i]["words"]) for i in idx)
        out.append({
            "start": sents[lo]["start"], "end": sents[hi - 1]["end"],
            "sentences": hi - lo,
            "speakers": [{"speaker": s, "share": round(100 * t / talk)} for s, t in spk.most_common()],
            "energy": _wmean([tones[i]["energy"] for i in idx], w),
            "positivity": _wmean([tones[i]["positivity"] for i in idx], w),
            "tone": tone_t.most_common(1)[0][0],
            "words_per_min": round(60 * words / talk) if talk else 0,
            "first_line": _quote(sents[lo]["text"], 90),
            "starts_after": scores[lo][1] if n else [],
        })
    return out


# --------------------------------------------------------------------------- techniques


def technique_notes(a: dict, profiles: list[dict], arc: dict | None) -> tuple[list[str], list[str]]:
    """Measured delivery patterns, and weak spots, each with counts and example times."""
    sents, tones = a["sentences"], a["tones"]
    pauses = delivery_pauses(a)
    notes, weak = [], []
    if arc and arc["energy_shape"] != "steady":
        lo, hi = arc["energy_range"]
        notes.append(f"Energy {arc['energy_shape']} over the recording (parts range {lo:.2f}–{hi:.2f}).")
    for p in profiles:
        who = f"{p['speaker']}: " if len(profiles) > 1 else ""
        if p["stressed_lines"] >= 2 and p["pause_before_stressed"] >= 2 and \
                p["pause_before_stressed"] / p["stressed_lines"] >= 0.4:
            times = [sents[i]["start"] for i in range(len(sents)) if sents[i]["speaker"] == p["speaker"]
                     and _stressed(tones[i]) and _paused_before(pauses, sents, i)]
            notes.append(f"{who}pauses before {p['pause_before_stressed']} of {p['stressed_lines']} "
                         f"stressed lines ({_times(times)}).")
        if p["emphasis_per_100_words"] >= 1.5:
            notes.append(f"{who}stresses about {p['emphasis_per_100_words']:.1f} words per 100.")
        if p["pace_style"] == "varied":
            notes.append(f"{who}changes pace a lot (fastest at {ts(sents[p['fastest']]['start'], False)}, "
                         f"slowest at {ts(sents[p['slowest']]['start'], False)}).")
        if p["expressive_share"] >= 0.4:
            notes.append(f"{who}lively pitch in {round(100 * p['expressive_share'])}% of sentences.")
        if p["monotone_share"] >= 0.4 and p["sentences"] >= 3:
            weak.append(f"{who}monotone pitch in {round(100 * p['monotone_share'])}% of sentences.")
        if p["energy_style"] == "dynamic":
            notes.append(f"{who}wide energy range ({p['energy_range'][0]:.2f}–{p['energy_range'][1]:.2f}).")
        elif p["energy_style"] == "even" and p["sentences"] >= 6:
            weak.append(f"{who}energy hardly changes ({p['energy_range'][0]:.2f}–{p['energy_range'][1]:.2f}).")
    rising = [s["start"] for s, t in zip(sents, tones) if t["ending"] == "rising"]
    if len(rising) >= 2:
        notes.append(f"{len(rising)} rising, question-like endings ({_times(rising)}).")
    for kind, word in (("faster", "speeds up"), ("slower", "slows down")):
        hits = [s["start"] for s, t in zip(sents, tones) if kind in t["vs_usual"]]
        if len(hits) >= 2:
            notes.append(f"{word.capitalize()} for {len(hits)} sentences ({_times(hits)}).")
    s = a.get("sounds") or {}
    under = [m for m in s.get("music", []) if m.get("under_speech")]
    if under:
        moods = Counter(w for m in under for w in m["mood"]).most_common(2)
        mood = " / ".join(w for w, _ in moods) or "background"
        article = "an" if mood[0] in "aeiou" else "a"
        notes.append(f"Music under the speech sets {article} {mood} mood "
                     f"({round(100 * s.get('speech_music_overlap', 0))}% of speech).")
    groups = Counter(ev["sound"].split(",")[0].lower() for ev in s.get("events", []) if ev["confidence"] >= 0.35)
    if groups:
        notes.append("Sounds that mark moments: " + ", ".join(f"{n} ×{c}" for n, c in groups.most_common(4)) + ".")
    filled = [p for p in a["pauses"] if p["position"] == "middle" and p["kind"] == "sound"]
    if filled:
        notes.append(f"{len(filled)} break(s) with no words but loud sound, often applause or laughter after a "
                     f"strong line ({_times(p['start'] for p in filled)}); check the line before each.")
    dead = [p for p in a["pauses"] if p["position"] == "middle" and p["kind"] == "dead_air"]
    if dead:
        weak.append(f"{len(dead)} stretch(es) of dead air, 4 s or more ({_times(p['start'] for p in dead)}).")
    b = s.get("balance") or {}
    if b.get("problems"):
        weak.append(f"Music too loud under the voice at {_times(p['start'] for p in b['problems'])}.")
    return notes, weak


# --------------------------------------------------------------------------- all together


def build(a: dict) -> dict:
    """The full study of one analysed file (the result of pipeline.analyze_tone)."""
    sents, tones = a.get("sentences") or [], a.get("tones") or []
    out = {"duration": a["duration"], "sentences": len(sents), "arc": None, "moments": [],
           "delivery": [], "sections": [], "techniques": [], "weak_spots": [], "note": None}
    if not sents or len(tones) != len(sents):
        out["note"] = "No speech was detected, so there is no delivery to study."
        out["moments"] = key_moments({**a, "sentences": [], "tones": []}) if a.get("sounds") else []
        return out
    out["delivery"] = delivery_profiles(a)
    if len(sents) < MIN_SENTENCES:
        out["note"] = (f"Only {len(sents)} sentence(s) of speech: too little for an arc or sections. "
                       "See the delivery notes and the tone per sentence instead.")
    else:
        out["arc"] = emotional_arc(a)
        out["sections"] = sections(a)
    out["moments"] = key_moments(a)
    out["techniques"], out["weak_spots"] = technique_notes(a, out["delivery"], out["arc"])
    return out
