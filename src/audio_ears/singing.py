"""Singing: is the voice in tune, in key and on the beat?

Measuring (slow, cached) and judging (fast, depends on the style) are separate:

* measure(): pitch of the separated vocal every 10 ms (pYIN for voiced/unvoiced and the
  rough note, YIN for the exact pitch), split into notes; the song's tuning and key;
  the beat grid of the backing track; vocal-to-backing level.
* judge(): applies a style preset (pop, R&B, rap, jazz, classical, …) and returns
  issues in the validation format plus a summary.

Western 12-note music with one lead voice. A second voice singing at the same time
(harmonies, duets, choirs) confuses the pitch tracker, and raga or maqam scales, which
use notes between Western semitones, are not supported yet.
Thresholds come from common music practice (listeners start to hear a held note as out
of tune at roughly 25–50 cents, a semitone being 100); they haven't been tuned on a
set of real songs yet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .music import KEYS, MAJOR, MINOR, estimate_key

TRACK_SR = 11025
HOP = 0.01  # seconds per pitch frame
FMIN, FMAX = 65.4, 1046.5  # C2–C6
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# ---------------------------------------------------------------------------- styles


@dataclass(frozen=True)
class Style:
    name: str
    label: str
    pitch: bool = True  # judge tuning and key at all
    held: float = 0.25  # a note this long (s) is judged for tuning
    tune_nice: float = 28.0  # cents off that's worth a look
    tune_should: float = 40.0
    extra_notes: tuple[int, ...] = ()  # allowed outside the scale (semitones above the key)
    vibrato_max: float = 1.0  # semitones half-width before it sounds exaggerated
    robotic_ok: bool = False  # snapped (autotuned) pitch is the style
    beat: bool = True  # judge timing against the beat
    grid: int = 2  # subdivisions per beat (2 = eighths, 4 = sixteenths)
    swing: bool = False
    late_nice: float = 0.07  # seconds a line may sit off the singer's usual placement
    late_should: float = 0.12
    buried_db: float = -6.0  # vocal this far below the backing is hard to hear


BLUE = (3, 6, 10)  # b3, b5, b7
STYLES = {
    "pop": Style("pop", "pop / ballad"),
    "rnb": Style("rnb", "R&B / soul", held=0.4, tune_nice=32, tune_should=45, extra_notes=BLUE,
                 late_nice=0.09, late_should=0.15),
    "rock": Style("rock", "rock / metal", tune_nice=32, tune_should=45, buried_db=-9.0),
    "rap": Style("rap", "rap / spoken", pitch=False, grid=4, late_nice=0.06, late_should=0.1),
    "jazz": Style("jazz", "jazz / blues", tune_nice=32, tune_should=45, extra_notes=BLUE, swing=True,
                  late_nice=0.12, late_should=0.2),
    "classical": Style("classical", "classical / opera", held=0.35, vibrato_max=1.8, beat=False),
    "autotune": Style("autotune", "autotuned / electronic", tune_nice=20, tune_should=35, robotic_ok=True),
}
STYLE_NAMES = ("auto",) + tuple(STYLES)
NO_VOICE = 1.5  # seconds of pitched voice needed before judging a song


# ---------------------------------------------------------------------------- pitch


def active_spans(db: np.ndarray, hop: float = HOP, rel: float = 30.0, gap: float = 0.3,
                 pad: float = 0.1) -> list[tuple[float, float]]:
    """Where the vocal track is clearly sounding (louder than its loud parts minus `rel` dB)."""
    if len(db) == 0:
        return []
    floor = max(-55.0, float(np.percentile(db, 95)) - rel)
    on = db > floor
    spans: list[list[float]] = []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            a, b = i * hop - pad, j * hop + pad
            if spans and a - spans[-1][1] <= gap:
                spans[-1][1] = b
            else:
                spans.append([max(0.0, a), b])
            i = j
        else:
            i += 1
    end = len(db) * hop
    return [(round(a, 2), round(min(b, end), 2)) for a, b in spans if b - a >= 0.15]


def pitch_track(vocal: np.ndarray, sr: int) -> dict:
    """Pitch (MIDI note number, NaN when unvoiced) and level every 10 ms."""
    import librosa

    y = librosa.resample(vocal.astype(np.float32), orig_sr=sr, target_sr=TRACK_SR, res_type="soxr_hq")
    hop = int(round(HOP * TRACK_SR))
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-9)
    midi = np.full(len(db), np.nan, dtype=np.float32)
    for a, b in active_spans(db):
        s, e = int(a * TRACK_SR), int(b * TRACK_SR)
        seg = y[s:e]
        if len(seg) < 2048:
            continue
        f0, voiced, _ = librosa.pyin(seg, fmin=FMIN, fmax=FMAX, sr=TRACK_SR, frame_length=1024,
                                     hop_length=hop, resolution=0.5)
        fine = librosa.yin(seg, fmin=FMIN, fmax=FMAX, sr=TRACK_SR, frame_length=1024, hop_length=hop)
        n = min(len(f0), len(fine))
        f0, voiced, fine = f0[:n], voiced[:n], fine[:n]
        # YIN is exact but makes octave slips; pYIN is steady but coarse: use YIN where they agree
        close = np.abs(12 * np.log2(np.maximum(fine, 1) / np.maximum(np.nan_to_num(f0, nan=1.0), 1))) < 1.0
        hz = np.where(close, fine, f0)
        m = np.where(voiced & np.isfinite(hz), 69 + 12 * np.log2(np.maximum(hz, 1) / 440.0), np.nan)
        k = int(round(a / HOP))
        k_end = min(len(midi), k + n)
        midi[k:k_end] = m[: k_end - k]
    return {"hop": HOP, "midi": midi, "db": db.astype(np.float32)}


def _median_filter(x: np.ndarray, k: int) -> np.ndarray:
    from scipy.ndimage import median_filter

    return median_filter(x, size=k, mode="nearest")


def segment_notes(midi: np.ndarray, hop: float = HOP, jump: float = 0.6, hold: float = 0.06,
                  bridge: float = 0.04, min_len: float = 0.05) -> list[dict]:
    """Split a pitch track into notes: a new note starts after a silence or when the
    pitch (smoothed over vibrato) moves away from the current note for `hold` seconds."""
    voiced = np.isfinite(midi)
    runs: list[tuple[int, int]] = []
    i, n = 0, len(midi)
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n:
            if voiced[j]:
                j += 1
                continue
            k = j
            while k < n and not voiced[k]:
                k += 1
            # bridge a tiny unvoiced gap when the pitch carries on across it
            if k < n and (k - j) * hop <= bridge and abs(midi[k] - midi[j - 1]) < jump:
                j = k
                continue
            break
        runs.append((i, j))
        i = j
    notes: list[dict] = []
    wide = max(3, int(round(0.25 / hop)) | 1)  # ~250 ms: longer than a vibrato cycle
    need = max(2, int(round(hold / hop)))
    for a, b in runs:
        seg = midi[a:b].astype(np.float64)
        filled = np.where(np.isfinite(seg), seg, np.nanmedian(seg))
        smooth = _median_filter(filled, min(wide, len(filled) | 1)) if len(filled) >= 3 else filled
        cuts = [0]
        center = smooth[0]
        away = 0
        for t in range(1, len(smooth)):
            if abs(smooth[t] - center) > jump:
                away += 1
                if away >= need:
                    cuts.append(t - away + 1)
                    center, away = smooth[t], 0
            else:
                away = 0
                center = float(np.median(smooth[cuts[-1]:t + 1]))
        cuts.append(len(smooth))
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            if (c1 - c0) * hop >= min_len:
                notes.append(describe_note(seg[c0:c1], smooth[c0:c1], (a + c0) * hop, hop))
    return notes


def describe_note(raw: np.ndarray, smooth: np.ndarray, start: float, hop: float) -> dict:
    n = len(raw)
    core = raw[int(n * 0.2): max(int(n * 0.2) + 1, int(np.ceil(n * 0.8)))]  # skip scoops and fall-offs
    core = core[np.isfinite(core)]
    pitch = float(np.median(core)) if len(core) else float(np.nanmedian(raw))
    from scipy.ndimage import uniform_filter1d

    filled = np.where(np.isfinite(raw), raw, np.nanmedian(raw))
    centre = uniform_filter1d(filled, size=max(3, int(round(0.37 / hop))), mode="nearest")  # ~2 vibrato cycles
    lo, hi = int(n * 0.2), max(int(n * 0.2) + 1, int(np.ceil(n * 0.8)))
    detr = (raw - centre)[lo:hi]  # middle of the note: the slide into the next one isn't vibrato
    detr = detr[np.isfinite(detr)]
    if len(detr) >= 5:
        extent = float(np.percentile(detr, 95) - np.percentile(detr, 5)) / 2
        crossings = int(np.sum(np.diff(np.sign(detr - detr.mean())) != 0))
        rate = crossings / 2 / (len(detr) * hop)
        steps = detr - np.convolve(detr, np.ones(5) / 5, mode="same")
        jitter = float(np.std(steps[2:-2]) * 100) if len(steps) > 6 else 0.0
        wobble = float(np.std(detr) * 100)
    else:
        extent, rate, jitter, wobble = 0.0, 0.0, 0.0, 0.0
    return {"start": round(start, 3), "end": round(start + n * hop, 3), "midi": round(pitch, 3),
            "vibrato": round(extent, 3), "vibrato_hz": round(rate, 1), "jitter": round(jitter, 1),
            "wobble": round(wobble, 1)}


# ---------------------------------------------------------------------------- tuning and key


def tuning_from_notes(notes: list[dict], min_len: float = 0.25) -> float:
    """The song's own reference (in semitones, −0.5…0.5): A4 = 440 Hz gives 0. Circular
    mean of how far held notes sit from the 440 grid, so a song tuned a bit low isn't
    called flat throughout."""
    held = [n for n in notes if n["end"] - n["start"] >= min_len]
    if len(held) < 4:
        return 0.0
    ang = np.array([2 * np.pi * (n["midi"] - round(n["midi"])) for n in held])
    w = np.array([n["end"] - n["start"] for n in held])
    off = np.angle(np.sum(w * np.exp(1j * ang))) / (2 * np.pi)
    return round(float(off), 3)


def key_from_notes(notes: list[dict]) -> dict:
    """Key from the sung notes (duration-weighted pitch classes vs key profiles)."""
    hist = np.zeros(12)
    for n in notes:
        hist[int(round(n["midi"])) % 12] += n["end"] - n["start"]
    if hist.sum() <= 0:
        return {"key": None, "mode": None, "confidence": 0.0}
    scores = []
    for mode, prof in (("major", MAJOR), ("minor", MINOR)):
        for k in range(12):
            scores.append((float(np.corrcoef(hist, np.roll(prof, k))[0, 1]), KEYS[k], mode))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    return {"key": f"{best[1]} {best[2]}", "mode": best[2], "confidence": round(best[0], 2),
            "margin": round(best[0] - second[0], 2)}


def parse_key(text: str) -> tuple[int, str]:
    """"A minor", "Am", "F# major", "Bb" → (pitch class, mode)."""
    t = text.strip().replace("♯", "#").replace("♭", "b")
    m = re.fullmatch(r"([A-Ga-g])([#b]?)\s*(m|min|minor|maj|major)?", t, flags=re.I)
    if not m:
        raise ValueError(f"can't read the key '{text}'; write it like 'A minor' or 'F# major'")
    pc = NOTE_NAMES.index(m.group(1).upper())
    pc = (pc + (1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0)) % 12
    mode = "minor" if (m.group(3) or "").lower() in ("m", "min", "minor") else "major"
    return pc, mode


def scale(tonic: int, mode: str, extra: tuple[int, ...] = ()) -> set[int]:
    steps = (0, 2, 4, 5, 7, 9, 11) if mode == "major" else (0, 2, 3, 5, 7, 8, 10, 11, 9)
    # minor also allows the raised 6th and 7th (harmonic / melodic minor)
    return {(tonic + s) % 12 for s in steps + tuple(extra)}


def note_name(midi_round: int) -> str:
    return f"{NOTE_NAMES[midi_round % 12]}{midi_round // 12 - 1}"


# ---------------------------------------------------------------------------- beat


def beat_grid(backing: np.ndarray, sr: int) -> dict:
    """Beat times of the backing track and whether it keeps a steady beat."""
    import librosa

    if len(backing) < sr * 6:
        return {"tempo_bpm": None, "beats": [], "steady": False}
    y = librosa.resample(backing.astype(np.float32), orig_sr=sr, target_sr=22050, res_type="soxr_hq")
    onset = librosa.onset.onset_strength(y=y, sr=22050)
    if onset.max() <= 0:
        return {"tempo_bpm": None, "beats": [], "steady": False}
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=22050, units="time")
    beats = [round(float(b), 3) for b in beats]
    steady = False
    if len(beats) >= 8:
        ibi = np.diff(beats)
        steady = bool(np.std(ibi) / np.mean(ibi) < 0.08)
    return {"tempo_bpm": round(float(np.atleast_1d(tempo)[0]), 1), "beats": beats, "steady": steady}


def grid_points(beats: list[float], grid: int, swing: bool) -> np.ndarray:
    pts = []
    for a, b in zip(beats[:-1], beats[1:]):
        d = b - a
        if swing and grid == 2:
            pts += [a, a + d * 2 / 3]
        else:
            pts += [a + d * k / grid for k in range(grid)]
    if beats:
        pts.append(beats[-1])
    return np.array(pts)


def onset_offsets(onsets: list[float], points: np.ndarray) -> np.ndarray:
    """Signed distance (s) from each onset to the nearest grid point (+ = late)."""
    if len(points) == 0 or not onsets:
        return np.array([])
    x = np.asarray(onsets)
    idx = np.clip(np.searchsorted(points, x), 1, len(points) - 1)
    left, right = points[idx - 1], points[idx]
    nearest = np.where(x - left < right - x, left, right)
    inside = (x >= points[0] - 0.1) & (x <= points[-1] + 0.1)
    return np.where(inside, x - nearest, np.nan)


def phrases(notes: list[dict], gap: float = 0.35) -> list[list[int]]:
    out: list[list[int]] = []
    for k, n in enumerate(notes):
        if out and n["start"] - notes[out[-1][-1]]["end"] < gap:
            out[-1].append(k)
        else:
            out.append([k])
    return out


# ---------------------------------------------------------------------------- measure


def backing_chroma_at(chroma: np.ndarray, hop_s: float, start: float, end: float) -> list[float]:
    a, b = int(start / hop_s), max(int(start / hop_s) + 1, int(np.ceil(end / hop_s)))
    c = chroma[:, a:b].mean(axis=1) if b <= chroma.shape[1] and a < chroma.shape[1] else np.zeros(12)
    top = c.max()
    return [round(float(v / top), 2) if top > 0 else 0.0 for v in c]


def measure(vocal: np.ndarray, backing: np.ndarray | None, sr: int, log=print) -> dict:
    """All measurements for one song (no style applied). JSON friendly, so it can be cached."""
    import librosa

    log("Tracking the sung pitch…")
    tr = pitch_track(vocal, sr)
    notes = segment_notes(tr["midi"])
    active = active_spans(tr["db"])
    vocal_time = sum(b - a for a, b in active)
    out = {"notes": notes, "vocal_time": round(vocal_time, 1), "active": active,
           "voiced_time": round(float(np.isfinite(tr["midi"]).sum() * HOP), 1)}
    # syllable attacks of the vocal (for rap and for timing without clear notes)
    y = librosa.resample(vocal.astype(np.float32), orig_sr=sr, target_sr=22050, res_type="soxr_hq")
    on = librosa.onset.onset_detect(y=y, sr=22050, units="time", backtrack=False)
    db = tr["db"]
    loud = [round(float(t), 3) for t in on if db[min(len(db) - 1, int(t / HOP))] > np.percentile(db, 95) - 30]
    out["attacks"] = loud

    has_backing = backing is not None and np.sqrt(np.mean(np.square(backing))) > 1e-3
    out["has_backing"] = bool(has_backing)
    if has_backing:
        log("Reading the key and beat of the music…")
        bk = estimate_key(backing, sr)
        out["backing_key"] = bk
        out["tuning"] = round(float(librosa.estimate_tuning(y=backing.astype(np.float32), sr=sr)), 3)
        out["beat"] = beat_grid(backing, sr)
        hop_len = 2048
        chroma = librosa.feature.chroma_cqt(y=backing.astype(np.float32), sr=sr, hop_length=hop_len,
                                            tuning=out["tuning"])
        hop_s = hop_len / sr
        for n in notes:
            n["backing"] = backing_chroma_at(chroma, hop_s, n["start"], n["end"])
        # vocal vs backing level while singing, second by second
        gaps = []
        for a, b in active:
            for s in np.arange(a, b - 0.999, 1.0):
                v = vocal[int(s * sr):int((s + 1) * sr)]
                m = backing[int(s * sr):int((s + 1) * sr)]
                if len(v) and len(m):
                    gaps.append(20 * np.log10((np.sqrt(np.mean(v ** 2)) + 1e-9) / (np.sqrt(np.mean(m ** 2)) + 1e-9)))
        out["vocal_over_backing_db"] = round(float(np.median(gaps)), 1) if gaps else None
    else:
        out["backing_key"] = None
        out["tuning"] = tuning_from_notes(notes)
        out["beat"] = {"tempo_bpm": None, "beats": [], "steady": False}
        out["vocal_over_backing_db"] = None
    out["vocal_key"] = key_from_notes([n for n in notes if n["end"] - n["start"] >= 0.15])
    return out


# ---------------------------------------------------------------------------- judge


def detect_style(m: dict) -> tuple[str, list[str]]:
    """Guess the style from the measurements; returns (style name, reasons)."""
    notes = m["notes"]
    sung = sum(n["end"] - n["start"] for n in notes if n["end"] - n["start"] >= 0.15)
    share = sung / m["vocal_time"] if m["vocal_time"] else 0.0
    reasons = []
    if m["vocal_time"] >= 5 and share < 0.25:
        return "rap", [f"mostly spoken rhythm ({round(100 * share)}% held notes)"]
    reasons.append(f"sung ({round(100 * share)}% held notes)")
    held = [n for n in notes if n["end"] - n["start"] >= 0.3]
    if len(held) >= 6 and np.median([n["wobble"] for n in held]) < 4 and \
            np.median([n["vibrato"] for n in held]) < 0.06:
        return "autotune", reasons + ["pitch snapped to exact notes (autotune)"]
    beat = m["beat"]
    if m["has_backing"] and not beat["steady"]:
        if len(held) >= 6 and np.median([n["vibrato"] for n in held]) >= 0.5:
            return "classical", reasons + ["no steady beat, wide vibrato"]
    return "pop", reasons


def _key_for(m: dict, key: str | None) -> tuple[int | None, str | None, str]:
    if key:
        pc, mode = parse_key(key)
        return pc, mode, "given"
    for src, k in (("the music", m.get("backing_key")), ("the voice", m.get("vocal_key"))):
        if k and k.get("key") and k.get("confidence", 0) >= 0.5:
            name, mode = k["key"].split()
            return KEYS.index(name), mode, src
    return None, None, "unknown"


def _ts(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def judge(m: dict, style: str = "auto", key: str | None = None) -> tuple[list[dict], dict]:
    """Issues (validation format) and a summary for the measured song."""
    from .validate import issue

    if style not in STYLE_NAMES:
        raise ValueError(f"unknown style '{style}'; choose one of: {', '.join(STYLE_NAMES)}")
    reasons: list[str] = []
    if m.get("voiced_time", 0) < NO_VOICE:
        return [], {"style": None, "style_label": "no singing found", "style_reasons": [], "notes": 0,
                    "vocal_time": m.get("vocal_time", 0),
                    "pitch_note": "no clear singing voice found (an instrumental, or the voice couldn't be "
                                  "separated from the music): tuning and timing not judged"}
    if style == "auto":
        style, reasons = detect_style(m)
    st = STYLES[style]
    notes = m["notes"]
    issues: list[dict] = []
    summary: dict = {"style": st.name, "style_label": st.label, "style_reasons": reasons,
                     "notes": len(notes), "vocal_time": m["vocal_time"]}

    tonic, mode, key_src = _key_for(m, key)
    summary["key"] = f"{NOTE_NAMES[tonic]} {mode}" if tonic is not None else None
    summary["key_source"] = key_src
    tune = m.get("tuning") or 0.0
    summary["tuning_cents"] = round(100 * tune)

    held = [n for n in notes if n["end"] - n["start"] >= st.held]
    if st.pitch and held:
        allowed = scale(tonic, mode, st.extra_notes) if tonic is not None else None
        cents = []
        in_tune = 0
        flagged: list[tuple[dict, float, str]] = []
        for n in held:
            rel = n["midi"] - tune
            near = int(round(rel))
            c = (rel - near) * 100
            n["note"], n["cents"] = note_name(near), round(c)
            cents.append(c)
            if abs(c) < st.tune_nice:
                in_tune += 1
            else:
                flagged.append((n, c, "should" if abs(c) >= st.tune_should else "nice"))
            if allowed is not None and near % 12 not in allowed:
                played = n.get("backing", [0] * 12)[near % 12] >= 0.6
                if not played:
                    sev = "should" if m["has_backing"] else "nice"  # without music the key is only a guess
                    issues.append(issue("key", sev, f"held {n['note']} is outside {summary['key']} "
                                                    "and the music isn't playing it (sounds like a wrong note)",
                                        n["start"], n["end"]))
        summary["in_tune_share"] = round(in_tune / len(held), 3)
        summary["held_notes"] = len(held)
        summary["average_cents"] = round(float(np.mean(cents)))
        for group in _group(flagged):
            sev = "should" if any(s == "should" for _, _, s in group) else "nice"
            avg = np.mean([c for _, c, _ in group])
            way = "sharp" if avg > 0 else "flat"
            names = ", ".join(n["note"] for n, _, _ in group[:4])
            if len(group) > 1:
                what = f"{len(group)} held notes {way} by about {abs(round(avg))} cents ({names})"
            elif abs(avg) >= 40:  # nearly half-way: could be heard as either note
                n0 = group[0][0]
                other = note_name(int(round(n0["midi"] - tune)) + (1 if avg > 0 else -1))
                what = f"held note sits between {n0['note']} and {other} ({abs(round(avg))} cents off {n0['note']})"
            else:
                what = f"held {group[0][0]['note']} {way} by {abs(round(avg))} cents"
            issues.append(issue("pitch", sev, what, group[0][0]["start"], group[-1][0]["end"]))
        mean = float(np.mean(cents))
        if len(held) >= 8 and abs(mean) >= 15:
            issues.append(issue("pitch", "should" if abs(mean) >= 25 else "nice",
                                f"sings {'sharp' if mean > 0 else 'flat'} overall, by about "
                                f"{abs(round(mean))} cents on held notes"))
        # how the voice moves within notes
        long = [n for n in notes if n["end"] - n["start"] >= 0.3]
        if long and not st.robotic_ok and len(long) >= 6 and \
                np.median([n["wobble"] for n in long]) < 4 and np.median([n["vibrato"] for n in long]) < 0.06:
            issues.append(issue("pitch", "nice", "pitch is snapped to exact notes with no natural movement "
                                                 "(sounds autotuned or robotic); fine if that's the style"))
        wobbly = [n for n in long if n["jitter"] >= 25]
        for n in wobbly[:5]:
            issues.append(issue("vocal", "nice", f"pitch garbles inside a held note (jitter {round(n['jitter'])} cents)",
                                n["start"], n["end"]))
        wide = [n for n in long if n["vibrato"] > st.vibrato_max]
        if wide:
            issues.append(issue("vocal", "nice", f"very wide vibrato on {len(wide)} note"
                                                 f"{'s' if len(wide) > 1 else ''} (±{max(n['vibrato'] for n in wide):.1f} "
                                                 "semitones), can sound wobbly", wide[0]["start"], wide[0]["end"]))
    elif not st.pitch:
        summary["pitch_note"] = "pitch not judged (rap / spoken)"

    # timing
    beat = m["beat"]
    summary["tempo_bpm"] = beat.get("tempo_bpm")
    summary["steady_beat"] = beat.get("steady")
    if st.beat and beat.get("steady") and beat.get("beats"):
        pts = grid_points(beat["beats"], st.grid, st.swing)
        if st.pitch:
            sung = [n for n in notes if n["end"] - n["start"] >= 0.1]
            lines = [[sung[k]["start"] for k in ph] for ph in phrases(sung)]
        else:
            lines = split_lines(m.get("attacks", []))
        onsets = [t for line in lines for t in line]
        off = onset_offsets(onsets, pts)
        ok = off[np.isfinite(off)]
        if len(ok) >= 6:
            usual = float(np.median(ok))
            summary["behind_beat_ms"] = round(1000 * usual)
            late = 0
            for run in off_beat_runs(onsets, off - usual, st.late_nice):
                d = float(np.median([v for _, v in run]))
                late += 1
                sev = "should" if abs(d) >= st.late_should else "nice"
                issues.append(issue("timing", sev, f"{len(run)} notes in a row come in "
                                                   f"{'late' if d > 0 else 'early (rushed)'} by about "
                                                   f"{abs(round(1000 * d))} ms against the beat",
                                    run[0][0], run[-1][0]))
            summary["lines_checked"] = sum(1 for line in lines if len(line) >= 3)
            summary["stretches_off_beat"] = late
    elif st.beat:
        summary["timing_note"] = "no steady beat in the music: timing not judged"
    else:
        summary["timing_note"] = "free tempo style: timing not judged"

    # level against the backing
    gap = m.get("vocal_over_backing_db")
    summary["vocal_over_backing_db"] = gap
    if gap is not None:
        if gap < st.buried_db:
            issues.append(issue("mix", "should" if gap < st.buried_db - 4 else "nice",
                                f"vocal is buried: {abs(gap):.0f} dB below the music"))
        elif gap > 12:
            issues.append(issue("mix", "nice", f"vocal sits far above the music ({gap:.0f} dB): sounds detached"))
    return issues, summary


def _group(flagged: list[tuple[dict, float, str]], gap: float = 2.0) -> list[list]:
    """Out-of-tune notes close together and off the same way become one issue."""
    groups: list[list] = []
    for item in flagged:
        n, c, _ = item
        if groups:
            pn, pc, _ = groups[-1][-1]
            if n["start"] - pn["end"] <= gap and np.sign(c) == np.sign(pc):
                groups[-1].append(item)
                continue
        groups.append([item])
    return groups


def off_beat_runs(onsets: list[float], dev: np.ndarray, limit: float, min_run: int = 3) -> list[list]:
    """Stretches of at least `min_run` notes in a row that all sit off the singer's usual
    placement the same way. Each note must be off by 70% of the limit and the stretch's
    median by the full limit (one sloppy note is normal; a whole stretch is audible)."""
    runs: list[list] = []
    cur: list = []
    for t, d in zip(onsets, dev):
        if np.isfinite(d) and abs(d) >= 0.7 * limit and (not cur or np.sign(d) == np.sign(cur[-1][1])):
            cur.append((t, float(d)))
            continue
        if len(cur) >= min_run:
            runs.append(cur)
        cur = [(t, float(d))] if np.isfinite(d) and abs(d) >= 0.7 * limit else []
    if len(cur) >= min_run:
        runs.append(cur)
    return [r for r in runs if abs(np.median([v for _, v in r])) >= limit]


def split_lines(attacks: list[float], gap: float = 0.5) -> list[list[float]]:
    """Attacks separated by a pause longer than `gap` start a new line."""
    lines: list[list[float]] = []
    for t in attacks:
        if lines and t - lines[-1][-1] <= gap:
            lines[-1].append(t)
        else:
            lines.append([t])
    return lines
