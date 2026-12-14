"""Checks for a finished voiceover: loudness, noise, glitches, unclear words, and the
score that sums up every check (script, readings, naturalness included).

Every problem becomes an issue {check, severity, time, end, text}. Severity:
  must   – a listener will notice or the meaning changes (fix before publishing)
  should – noticeable to a careful listener or a platform
  nice   – polish
"""

from __future__ import annotations

import numpy as np

# loudness targets: integrated LUFS and the highest true peak (dBTP)
TARGETS = {
    "youtube": (-14.0, -1.0), "spotify": (-14.0, -1.0), "tiktok": (-14.0, -1.0),
    "instagram": (-14.0, -1.0), "podcast": (-16.0, -1.0), "apple": (-16.0, -1.0),
    "audiobook": (-20.0, -3.0), "broadcast": (-23.0, -1.0),
}
WEIGHT = {"must": 15, "should": 5, "nice": 1}
CHECK_CAP = 40  # one kind of problem can cost at most this many points

CLIP_LEVEL = 0.999
CLIP_RUN = 3  # samples in a row at full scale
CLICK_DB = 20.0  # a click stands this far above the high-frequency level on both sides
CLICK_MAX_MS = 4
CLICK_FLOOR_DB = -45.0
FAINT_CLICK_DB = 0.0  # a click whose peak stays below the voice's usual level is a faint mouth click
DROPOUT = 0.015  # seconds of digital silence inside speech
LOW_PROB = 0.4


def issue(check: str, severity: str, text: str, time: float | None = None, end: float | None = None,
          **extra) -> dict:
    return {"check": check, "severity": severity, "text": text, "time": time, "end": end, **extra}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _merge(times: list[tuple[float, float]], gap: float) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(times):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


# --------------------------------------------------------------------------- loudness


def true_peak_db(audio: np.ndarray) -> float:
    """Peak after 4× oversampling (catches peaks between samples)."""
    from scipy.signal import resample_poly

    x = audio if audio.ndim == 2 else audio[:, None]
    peak = max(float(np.max(np.abs(resample_poly(x[:, c], 4, 1)))) for c in range(x.shape[1]))
    return round(20 * np.log10(peak), 1) if peak > 0 else -120.0


def loudness(audio: np.ndarray, sr: int, target: str = "youtube") -> dict:
    """Integrated loudness (LUFS), true peak and how they compare with the platform."""
    import pyloudnorm as pyln

    want_lufs, max_peak = TARGETS.get(target, TARGETS["youtube"])
    x = audio if audio.ndim == 2 else audio[:, None]
    lufs = None
    if len(x) >= int(0.4 * sr):
        value = pyln.Meter(sr).integrated_loudness(x)
        lufs = None if not np.isfinite(value) else round(float(value), 1)
    return {"target": target, "target_lufs": want_lufs, "target_peak_db": max_peak, "lufs": lufs,
            "true_peak_db": true_peak_db(x) if x.size else -120.0}


def loudness_issues(lv: dict) -> list[dict]:
    out = []
    if lv["lufs"] is None:
        return [issue("loudness", "should", "too short or too quiet to measure loudness")]
    diff = lv["lufs"] - lv["target_lufs"]
    where = f"{lv['target']} aims for {lv['target_lufs']:.0f} LUFS"
    if diff <= -6:
        out.append(issue("loudness", "should", f"too quiet: {lv['lufs']:.1f} LUFS ({where}); raise it by "
                                               f"about {-diff:.0f} dB"))
    elif diff <= -2:
        out.append(issue("loudness", "nice", f"a bit quiet: {lv['lufs']:.1f} LUFS ({where})"))
    elif diff >= 2:
        sev = "should" if lv["true_peak_db"] > lv["target_peak_db"] else "nice"
        out.append(issue("loudness", sev, f"louder than needed: {lv['lufs']:.1f} LUFS ({where}); the platform "
                                          "will turn it down, so the extra loudness only costs dynamics"))
    if lv["true_peak_db"] > lv["target_peak_db"]:
        out.append(issue("loudness", "should", f"peaks reach {lv['true_peak_db']:.1f} dBTP (keep below "
                                               f"{lv['target_peak_db']:.0f} dBTP to avoid distortion after encoding)"))
    return out


def noise_issues(noise: dict) -> list[dict]:
    snr = noise.get("snr_db")
    if snr is None:
        return []
    if snr < 15:
        return [issue("noise", "should", f"noisy background (speech only {snr:.0f} dB above the noise)")]
    if snr < 25:
        return [issue("noise", "nice", f"some background noise (speech {snr:.0f} dB above it; 30 dB+ is clean)")]
    return []


# --------------------------------------------------------------------------- glitches


def clipping(audio: np.ndarray, sr: int) -> list[dict]:
    """Stretches where the waveform is flattened at full scale."""
    x = np.abs(audio if audio.ndim == 1 else audio.max(axis=1))
    spans = [(a / sr, b / sr) for a, b in _runs(x >= CLIP_LEVEL) if b - a >= CLIP_RUN]
    return [{"start": round(a, 3), "end": round(b, 3)} for a, b in _merge(spans, 0.05)]


def clicks(audio: np.ndarray, sr: int) -> list[dict]:
    """Very short bursts of high-frequency energy that stand far above what comes just
    before AND just after (clicks, pops, bad splices). A consonant or a speech onset has
    sound on at least one side, so it doesn't count."""
    from scipy.ndimage import maximum_filter1d

    x = audio if audio.ndim == 1 else audio.mean(axis=1)
    hp = np.diff(x.astype(np.float64), n=2)
    hop = max(1, sr // 1000)  # 1 ms frames
    n = len(hp) // hop
    if n < 50:
        return []
    e = 10 * np.log10(np.mean(hp[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    peak_db = float(e.max())
    out = []
    for a, b in _runs(e >= max(CLICK_FLOOR_DB, peak_db - 50)):
        if b - a > CLICK_MAX_MS:
            continue
        top = e[a:b].max()
        left = e[max(0, a - 25):max(0, a - 3)]
        right = e[b + 3:b + 25]
        if len(left) < 10 or len(right) < 10:
            continue
        if top - left.max() >= CLICK_DB and top - right.max() >= CLICK_DB:
            out.append((a * hop / sr, b * hop / sr))
    # how loud is each click against the voice? (level of the louder half of 20 ms frames)
    f = max(1, int(0.02 * sr))
    k = len(x) // f
    rms = np.sqrt(np.mean(x[: k * f].astype(np.float64).reshape(k, f) ** 2, axis=1)) if k else np.zeros(1)
    level = float(np.percentile(rms, 75)) + 1e-9
    res = []
    for a, b in _merge(out, 0.05):
        seg = x[max(0, int((a - 0.002) * sr)):int((b + 0.002) * sr) + 1]
        peak = float(np.abs(seg).max()) if len(seg) else 0.0
        res.append({"start": round(a, 3), "end": round(b, 3),
                    "vs_voice_db": round(20 * np.log10(peak / level + 1e-12), 1)})
    return res


def dropouts(audio: np.ndarray, sr: int, speech: list[dict]) -> list[dict]:
    """Digital silence (exact zeros) in the middle of speech: a cut or a failed splice."""
    x = np.abs(audio if audio.ndim == 1 else audio.max(axis=1))
    out = []
    for r in speech:
        a, b = int((r["start"] + 0.05) * sr), int((r["end"] - 0.05) * sr)
        if b - a < sr * DROPOUT:
            continue
        for s, e in _runs(x[a:b] < 1e-6):
            if (e - s) / sr >= DROPOUT:
                out.append({"start": round((a + s) / sr, 3), "end": round((a + e) / sr, 3)})
    return out


def bandwidth(audio: np.ndarray, sr: int, speech: list[dict]) -> float | None:
    """Highest frequency (Hz) with real energy in the speech: low means muffled or phone-like."""
    from scipy.signal import welch

    x = audio if audio.ndim == 1 else audio.mean(axis=1)
    parts = [x[int(r["start"] * sr):int(r["end"] * sr)] for r in speech]
    y = np.concatenate(parts) if parts else x
    if len(y) < sr // 2:
        return None
    f, p = welch(y, sr, nperseg=4096)
    db = 10 * np.log10(p + 1e-20)
    above = np.flatnonzero(db >= db.max() - 60)
    return float(f[above[-1]]) if len(above) else None


def glitch_issues(clips: list[dict], clicks_: list[dict], drops: list[dict], top_hz: float | None,
                  duration: float) -> list[dict]:
    out = []
    for c in clips:
        out.append(issue("glitch", "should", "clipping (waveform flattened, sounds distorted)", c["start"], c["end"]))
    if len(clips) >= 10:
        for i in out:
            i["severity"] = "must"
    for c in clicks_:
        loud = c.get("vs_voice_db")
        if loud is not None and loud < FAINT_CLICK_DB:
            out.append(issue("glitch", "nice", f"faint click ({-loud:.0f} dB below the voice; often a mouth click)",
                             c["start"], c["end"]))
        else:
            out.append(issue("glitch", "should", "click or pop", c["start"], c["end"]))
    for d in drops:
        out.append(issue("glitch", "should", f"sound drops out for {1000 * (d['end'] - d['start']):.0f} ms "
                                             "in the middle of speech", d["start"], d["end"]))
    if top_hz is not None:
        if top_hz < 5500:
            out.append(issue("quality", "should", f"sounds like a phone line: nothing above {top_hz / 1000:.1f} kHz"))
        elif top_hz < 9000:
            out.append(issue("quality", "nice", f"slightly dull: nothing above {top_hz / 1000:.1f} kHz "
                                                "(a 22 kHz+ export sounds crisper)"))
    return out


# --------------------------------------------------------------------------- unclear words


def unclear_words(sentences: list[dict], untranscribed: list[dict]) -> list[dict]:
    """Words Whisper wasn't sure about: often mumbled, garbled or glitchy audio."""
    words = [w for s in sentences for w in s["words"]]
    out, run = [], []

    def flush():
        if run:
            low = min(w["probability"] for w in run)
            sev = "should" if len(run) >= 2 or low < 0.2 else "nice"
            text = " ".join(w["word"] for w in run)
            out.append(issue("clarity", sev, f"unclear word(s) \"{text}\" (transcriber confidence "
                                             f"{low:.2f})", run[0]["start"], run[-1]["end"]))
            run.clear()

    for w in words:
        if w.get("probability", 1.0) < LOW_PROB and (not run or w["start"] - run[-1]["end"] < 1.0):
            run.append(w)
        else:
            flush()
            if w.get("probability", 1.0) < LOW_PROB:
                run.append(w)
    flush()
    for m in untranscribed:
        out.append(issue("clarity", "should", "voice-like sound with no recognizable words", m["start"], m["end"]))
    return out


# --------------------------------------------------------------------------- naturalness


def naturalness_issues(nat: dict | None) -> list[dict]:
    if not nat or nat.get("mos") is None:
        return []
    out = []
    mos = nat["mos"]
    if mos < 2.5:
        out.append(issue("naturalness", "must", f"sounds robotic overall (naturalness {mos:.1f} of 5)"))
    elif mos < 3.2:
        out.append(issue("naturalness", "should", f"somewhat unnatural overall (naturalness {mos:.1f} of 5)"))
    for c in nat["chunks"]:
        if c["mos"] < 2.5 and c["mos"] < mos - 0.4:
            out.append(issue("naturalness", "should", f"less natural stretch ({c['mos']:.1f} of 5)",
                             c["start"], c["end"]))
    return out


def naturalness_word(mos: float | None) -> str:
    if mos is None:
        return "not measured"
    return ("very natural" if mos >= 4.0 else "natural" if mos >= 3.5 else "fairly natural" if mos >= 3.0
            else "somewhat robotic" if mos >= 2.5 else "robotic")


# --------------------------------------------------------------------------- score


def score(issues: list[dict]) -> int:
    lost: dict[str, float] = {}
    for i in issues:
        lost[i["check"]] = lost.get(i["check"], 0) + WEIGHT[i["severity"]]
    return int(max(0, 100 - sum(min(CHECK_CAP, v) for v in lost.values())))


def verdict(points: int, issues: list[dict]) -> str:
    if any(i["severity"] == "must" for i in issues):
        return "needs fixes before publishing" if points >= 50 else "major problems"
    return "ready to publish" if points >= 90 else "nearly ready" if points >= 75 else "needs work"
