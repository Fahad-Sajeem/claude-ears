"""Accuracy benchmarks for Claude Ears. Every number in benchmarks/RESULTS.md comes from here.

    uv run python benchmarks/run.py                 # everything (about 2 hours on a 4 GB GPU)
    uv run python benchmarks/run.py --suite singing # one suite: conversations, voiceover, singing, long

Data (downloaded once into benchmarks/data/, which git ignores):
  - LibriSpeech test-clean (CC BY 4.0, openslr.org/12): real people reading books.
  - JFK's 1962 Rice University speech (public domain, JFK Library via Wikimedia Commons).
Windows voices (David, Zira) speak the planted mispronunciations and digit-by-digit years.

Suites:
  conversations  LibriSpeech voices cut into 2-4 person conversations:
                 word error rate, speaker count, who said each word, speed.
  voiceover      real voices with one planted script change and one planted audio defect each,
                 plus Windows-voice clips with planted mispronunciations and digit readings.
                 Counts what was caught and what was flagged that wasn't planted.
  singing        generated songs (synthetic singer over piano/bass/drums) with planted sharp
                 notes, off-key notes and late lines. The vocal and music are given as separate
                 tracks (the separation model doesn't recognise a synthetic singer).
  long           the 17.7-minute JFK speech through the full study: speed on a long real file.

Results per case are kept in benchmarks/work/, so a stopped run picks up where it left off.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = ROOT / "data"
WORK = ROOT / "work"
sys.path.insert(0, str(REPO))  # tests.synth (song generator)

LIBRI_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
JFK_URL = ("https://upload.wikimedia.org/wikipedia/commons/5/50/"
           "Jfk_rice_university_we_choose_to_go_to_the_moon.ogg")
UA = {"User-Agent": "audio-ears-benchmark/0.1"}
# Earlier runs (seeds 2026, 7319) found tool bugs that were then fixed (speaker threshold,
# spelling variants, "used to", faint clicks); the reported numbers use a fresh seed for the
# checks that changed, so nothing was tuned on them.
SEED = 4481
SR = 16_000


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def quiet(_msg: str) -> None:
    pass


def download(url: str, target: Path) -> Path:
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading {url} …")
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(target)
    return target


# --------------------------------------------------------------------------- LibriSpeech


def librispeech() -> dict[str, list[dict]]:
    """speaker → utterances [{path, text, duration}] (sorted, deterministic)."""
    base = DATA / "librispeech"
    root = base / "LibriSpeech" / "test-clean"
    if not root.exists():
        archive = download(LIBRI_URL, base / "test-clean.tar.gz")
        log("Extracting LibriSpeech…")
        with tarfile.open(archive) as t:
            t.extractall(base, filter="data")
    out: dict[str, list[dict]] = {}
    for trans in sorted(root.glob("*/*/*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            uid, text = line.split(" ", 1)
            path = trans.parent / f"{uid}.flac"
            out.setdefault(uid.split("-")[0], []).append(
                {"path": path, "text": text.lower(), "duration": sf.info(path).duration})
    return out


def read16(path: Path) -> np.ndarray:
    """A LibriSpeech utterance with 10 ms fades, so joining two doesn't make a click."""
    y, sr = sf.read(path, dtype="float32")
    assert sr == SR and y.ndim == 1
    n = int(0.01 * SR)
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def limit(y: np.ndarray, ceiling_db: float) -> np.ndarray:
    """A true-peak limiter (peaks measured between samples too, 5 ms look-ahead, 80 ms
    release), so loud clips neither clip nor overshoot after conversion."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from scipy.signal import resample_poly

    ceiling = 10 ** (ceiling_db / 20)
    out = y.astype(np.float64)
    for _ in range(4):  # the gain change itself can add a little overshoot: repeat until under
        up = np.abs(resample_poly(out, 4, 1))[: 4 * len(out)]
        peak = np.pad(up, (0, 4 * len(out) - len(up))).reshape(-1, 4).max(axis=1)
        if peak.max() <= ceiling:
            break
        need = np.minimum(1.0, ceiling * 0.97 / np.maximum(maximum_filter1d(peak, int(0.005 * SR)), 1e-9))
        gain = np.minimum(need, uniform_filter1d(need, int(0.08 * SR)))
        gain = -maximum_filter1d(-gain, int(0.005 * SR))
        out = out * gain
    return out.astype(np.float32)


def floor_noise(n: int, rng) -> np.ndarray:
    return (rng.standard_normal(n) * 10 ** (-70 / 20)).astype(np.float32)


# --------------------------------------------------------------------------- text helpers


def norm_tokens(words) -> list[str]:
    """The validator's own normalisation (numbers as values, punctuation and case removed)."""
    from audio_ears.script import tokenize

    return [t.norm for t in tokenize(words)]


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def heard_words(a: dict) -> list[dict]:
    return [{**w, "speaker": s["speaker"]} for s in a["sentences"] for w in s["words"]]


# --------------------------------------------------------------------------- runner helpers


def cached_case(name: str, fn) -> dict:
    path = WORK / "results" / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    res = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def timed(fn, *args, **kw):
    t = time.perf_counter()
    out = fn(*args, **kw)
    return out, round(time.perf_counter() - t, 1)


# --------------------------------------------------------------------------- conversations

CONV_SPEAKERS = [2, 2, 2, 2, 3, 3, 3, 4, 4, 3]


def build_conversation(k: int, n_speakers: int, pool: dict[str, list[dict]], rng) -> tuple[Path, dict]:
    path = WORK / "audio" / f"conv{k:02d}.wav"
    ref_path = path.with_suffix(".json")
    if path.exists() and ref_path.exists():
        return path, json.loads(ref_path.read_text(encoding="utf-8"))
    who = rng.sample(sorted(pool), n_speakers)
    left = {s: [u for u in pool[s] if 2.5 <= u["duration"] <= 10] for s in who}
    for s in who:
        rng.shuffle(left[s])
    parts, turns, t, last = [floor_noise(int(0.5 * SR), np.random.default_rng(k))], [], 0.5, None
    n_turns = rng.randint(10, 14)
    while len(turns) < n_turns:
        s = rng.choice([x for x in who if x != last and left[x]] or who)
        if not left[s]:
            break
        u = left[s].pop()
        y = read16(u["path"])
        turns.append({"speaker": s, "start": round(t, 3), "end": round(t + len(y) / SR, 3), "text": u["text"]})
        gap = rng.uniform(0.3, 0.9)
        parts += [y, floor_noise(int(gap * SR), np.random.default_rng(len(turns)))]
        t += len(y) / SR + gap
        last = s
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.concatenate(parts), SR)
    ref = {"speakers": who, "turns": turns}
    ref_path.write_text(json.dumps(ref, indent=1), encoding="utf-8")
    return path, ref


def speaker_accuracy(words: list[dict], turns: list[dict]) -> tuple[float, int]:
    """Share of words given to the right person, with labels matched one-to-one (A = speaker 1…)."""
    from scipy.optimize import linear_sum_assignment

    pairs = []
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        turn = next((t for t in turns if t["start"] - 0.2 <= mid <= t["end"] + 0.2), None)
        if turn:
            pairs.append((w["speaker"], turn["speaker"]))
    if not pairs:
        return 0.0, 0
    hyp = sorted({h for h, _ in pairs}, key=str)
    ref = sorted({r for _, r in pairs})
    m = np.zeros((len(hyp), len(ref)))
    for h, r in pairs:
        m[hyp.index(h), ref.index(r)] += 1
    rows, cols = linear_sum_assignment(-m)
    return float(m[rows, cols].sum() / len(pairs)), len(pairs)


def suite_conversations(pool: dict[str, list[dict]]) -> dict:
    from audio_ears.pipeline import analyze_speech

    rng = random.Random(SEED)
    cases = []
    for k, n in enumerate(CONV_SPEAKERS):
        path, ref = build_conversation(k, n, pool, rng)

        def run(path=path, ref=ref):
            a, secs = timed(analyze_speech, path, language="en", log=quiet)
            hyp = heard_words(a)
            r_tok = norm_tokens(" ".join(t["text"] for t in ref["turns"]))
            h_tok = norm_tokens(hyp)
            acc, n_words = speaker_accuracy(hyp, ref["turns"])
            return {"audio_s": a["duration"], "seconds": secs, "ref_words": len(r_tok),
                    "word_errors": edit_distance(r_tok, h_tok), "speakers_true": len(ref["speakers"]),
                    "speakers_found": len(a["speakers"]), "speaker_word_accuracy": acc, "words_checked": n_words}

        res = cached_case(f"conv{k:02d}", run)
        log(f"conversation {k}: {res['speakers_true']} speakers → found {res['speakers_found']}, "
            f"WER {res['word_errors'] / res['ref_words']:.1%}, who-said-it {res['speaker_word_accuracy']:.1%}")
        cases.append(res)
    errors = sum(c["word_errors"] for c in cases)
    words = sum(c["ref_words"] for c in cases)
    by_n: dict[int, list] = {}
    for c in cases:
        by_n.setdefault(c["speakers_true"], []).append(c["speakers_found"] == c["speakers_true"])
    return {
        "conversations": len(cases),
        "audio_minutes": round(sum(c["audio_s"] for c in cases) / 60, 1),
        "wer": round(errors / words, 4), "words": words,
        "speaker_count_right": sum(c["speakers_found"] == c["speakers_true"] for c in cases),
        "speaker_count_by_n": {n: f"{sum(v)}/{len(v)}" for n, v in sorted(by_n.items())},
        "speaker_word_accuracy": round(float(np.average([c["speaker_word_accuracy"] for c in cases],
                                                        weights=[c["words_checked"] for c in cases])), 4),
        "seconds_per_audio_minute": round(float(np.median([60 * c["seconds"] / c["audio_s"] for c in cases])), 1),
        "cases": cases,
    }


# --------------------------------------------------------------------------- voiceover: real voices

STOP = set("""a an the and or but of to in on at by for with from as is was were are be been being it its
he she they them his her their we our you your i me my this that these those there here not no so then than
had has have do did does will would could should can may might must shall upon into out up down over very
who whom which what when where why how all any some more most such only own same too just""".split())
INSERT_WORDS = ["golden", "quietly", "winter", "bright", "suddenly", "ancient", "careful", "silver"]
SWAP_WORDS = ["umbrella", "pencil", "orange", "tractor", "volcano", "lantern", "cushion", "meadow"]
AUX = ["was", "is", "had", "could", "would", "will", "did", "do", "are", "were", "should", "can", "must"]
SCRIPT_KINDS = ["missing_word", "extra_word", "changed_word", "missing_not"]
DEFECTS = ["clipping", "clicks", "dropout", "noise", "phone", "too_quiet", "too_loud"]
DEFECT_CHECK = {"clipping": "glitch", "clicks": "glitch", "dropout": "glitch", "noise": "noise",
                "phone": "quality", "too_quiet": "loudness", "too_loud": "loudness"}
N_CLIPS = 12


def lufs(y: np.ndarray) -> float:
    import pyloudnorm as pyln

    return float(pyln.Meter(SR).integrated_loudness(y.astype(np.float64)))


def build_clip(k: int, utts: list[dict]) -> tuple[Path, dict]:
    """One speaker reading 18-35 s, levelled to -14 LUFS with true peaks limited to -2 dBTP."""
    path = WORK / "audio" / f"vo{k:02d}_clean.wav"
    ref_path = path.with_suffix(".json")
    if path.exists() and ref_path.exists():
        return path, json.loads(ref_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(100 + k)
    parts, spans, gaps, t, texts = [floor_noise(int(0.4 * SR), rng)], [], [], 0.4, []
    for u in utts:
        y = read16(u["path"])
        spans.append((round(t, 3), round(t + len(y) / SR, 3)))
        texts.append(u["text"])
        parts += [y, floor_noise(int(0.6 * SR), rng)]
        t += len(y) / SR
        gaps.append(round(t + 0.3, 3))
        t += 0.6
        if t >= 18:
            break
    y = np.concatenate(parts)
    for _ in range(3):  # level to -14 LUFS, true peaks limited to -2 dBTP
        y = limit((y * 10 ** ((-14 - lufs(y)) / 20)).astype(np.float32), -2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y, SR)
    ref = {"text": " ".join(texts), "spans": spans, "gaps": gaps[:-1]}
    ref_path.write_text(json.dumps(ref, indent=1), encoding="utf-8")
    return path, ref


def mutate_script(text: str, kind: str, rng) -> tuple[str, str]:
    """(changed script, the word a correct check must name)."""
    words = text.split()
    content = [i for i, w in enumerate(words) if w not in STOP and len(w) >= 5 and 2 <= i < len(words) - 2]
    i = rng.choice(content)
    if kind == "missing_word":
        new = rng.choice(INSERT_WORDS)
        return " ".join(words[:i] + [new] + words[i:]), new
    if kind == "extra_word":
        return " ".join(words[:i] + words[i + 1:]), words[i]
    if kind == "changed_word":
        new = rng.choice(SWAP_WORDS)
        return " ".join(words[:i] + [new] + words[i + 1:]), new
    aux = [j for j, w in enumerate(words) if w in AUX and j + 1 < len(words) and words[j + 1] != "not"]
    j = aux[0] + 1 if aux else 2
    return " ".join(words[:j] + ["not"] + words[j:]), "not"


def plant_defect(y: np.ndarray, kind: str, ref: dict, rng) -> tuple[np.ndarray, float | None]:
    """(damaged audio, time of the damage or None when it covers the whole clip)."""
    y = y.copy()
    a, b = ref["spans"][len(ref["spans"]) // 2]
    mid = round(a + (b - a) * rng.uniform(0.3, 0.7), 2)
    i = int(mid * SR)
    if kind == "clipping":
        seg = y[i:i + int(0.4 * SR)] * 6
        y[i:i + len(seg)] = np.clip(seg, -1, 1)
        return y, mid
    if kind == "clicks":  # one in a gap between sentences, one during speech
        for t in ([ref["gaps"][0]] if ref["gaps"] else []) + [mid]:
            j = int(t * SR)
            y[j] += 0.6
            y[j + 1] -= 0.4
        return y, mid
    if kind == "dropout":
        y[i:i + int(0.06 * SR)] = 0.0
        return y, mid
    if kind == "noise":
        speech_rms = np.sqrt(np.mean(np.concatenate([y[int(s * SR):int(e * SR)] for s, e in ref["spans"]]) ** 2))
        return (y + rng.standard_normal(len(y)).astype(np.float32) * speech_rms * 10 ** (-10 / 20)), None
    if kind == "phone":
        from scipy.signal import butter, sosfilt

        sos = butter(6, [300, 3400], btype="band", fs=SR, output="sos")
        out = sosfilt(sos, y).astype(np.float32)
        return out * (np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(out ** 2)) + 1e-9)), None
    if kind == "too_quiet":
        return y * 10 ** (-12 / 20), None
    # too_loud: +8 dB, limited at -0.2 dBTP: no clipping, but far louder than -14 LUFS
    return limit((y * 10 ** (8 / 20)).astype(np.float32), -0.2), None


def serious(issues: list[dict]) -> list[dict]:
    return [i for i in issues if i["severity"] in ("must", "should")]


def matches(i: dict, check: str, word: str | None = None, at: float | None = None) -> bool:
    if i["check"] != check:
        return False
    if word is not None and word.lower() not in i["text"].lower():
        return False
    if at is not None and i.get("time") is not None and abs(i["time"] - at) > 1.0:
        return False
    return True


def suite_voiceover_real(pool: dict[str, list[dict]]) -> dict:
    from audio_ears.pipeline import analyze_validation

    rng = random.Random(SEED + 1)
    speakers = sorted(pool)
    cases = []
    for k in range(N_CLIPS):
        utts = [u for u in pool[speakers[k % len(speakers)]] if u["duration"] >= 3][k // len(speakers) * 8:]
        path, ref = build_clip(k, utts)
        script_kind = SCRIPT_KINDS[k % len(SCRIPT_KINDS)]
        defect = DEFECTS[k % len(DEFECTS)]
        changed, word = mutate_script(ref["text"], script_kind, rng)
        damaged_path = path.with_name(f"vo{k:02d}_{defect}.wav")
        if not damaged_path.exists():
            y, _ = sf.read(path, dtype="float32")
            d, at = plant_defect(y, defect, ref, np.random.default_rng(200 + k))
            sf.write(damaged_path, d, SR, subtype="FLOAT")
            (damaged_path.with_suffix(".json")).write_text(json.dumps({"at": at}), encoding="utf-8")
        at = json.loads(damaged_path.with_suffix(".json").read_text(encoding="utf-8"))["at"]

        def run(path=path, ref=ref, changed=changed, damaged_path=damaged_path):
            (_, clean), secs = timed(analyze_validation, path, script=ref["text"], language="en", log=quiet)
            _, wrong_script = analyze_validation(path, script=changed, language="en", log=quiet)
            _, damaged = analyze_validation(damaged_path, script=ref["text"], language="en", log=quiet)
            keep = lambda r: [{k: i[k] for k in ("check", "severity", "text", "time")} for i in r["issues"]]
            return {"audio_s": sf.info(path).duration, "seconds": secs, "clean": keep(clean),
                    "clean_score": clean["score"], "wrong_script": keep(wrong_script), "damaged": keep(damaged),
                    "script_accuracy": clean["script"]["accuracy"]}

        res = cached_case(f"vo{k:02d}", run)
        caught_s = [i for i in res["wrong_script"] if matches(i, "script", word)]
        check = DEFECT_CHECK[defect]
        caught_d = [i for i in res["damaged"] if matches(i, check, at=at if defect in ("clipping", "dropout") else None)
                    and (defect != "clicks" or "click" in i["text"])
                    and (defect != "dropout" or "drops out" in i["text"])
                    and (defect != "clipping" or "clipping" in i["text"])]
        if defect == "clicks":
            caught_d = caught_d[:2]
        planted_d = 2 if defect == "clicks" else 1
        clean_flags = serious(res["clean"])
        extra_s = [i for i in serious(res["wrong_script"]) if i not in caught_s and i not in res["clean"]]
        extra_d = [i for i in serious(res["damaged"]) if i not in caught_d and i not in res["clean"]]
        cases.append({"clip": k, "script_kind": script_kind, "word": word, "script_caught": bool(caught_s),
                      "script_severity": caught_s[0]["severity"] if caught_s else None,
                      "defect": defect, "defect_planted": planted_d, "defect_caught": min(planted_d, len(caught_d)),
                      "defect_severity": caught_d[0]["severity"] if caught_d else None,
                      "clean_false_flags": [f"{i['check']}: {i['text']}" for i in clean_flags],
                      "clean_nice": sum(i["severity"] == "nice" for i in res["clean"]),
                      "other_new_flags": len(extra_s) + len(extra_d),
                      "clean_score": res["clean_score"], "script_accuracy": res["script_accuracy"],
                      "audio_s": res["audio_s"], "seconds": res["seconds"]})
        c = cases[-1]
        log(f"clip {k}: {script_kind} '{word}' {'caught' if c['script_caught'] else 'MISSED'} · {defect} "
            f"{c['defect_caught']}/{planted_d} · clean false flags {len(clean_flags)} · score {c['clean_score']}")
    return {"cases": cases}


# --------------------------------------------------------------------------- voiceover: Windows voices

PRON = [  # word, a common wrong pronunciation (IPA), sentence
    ("espresso", "ɛkspɹɛsoʊ", "She ordered an espresso before the long meeting."),
    ("nuclear", "nukjələɹ", "The nuclear plant will close next spring."),
    ("athlete", "æθəlit", "Every athlete trained hard for the final race."),
    ("specific", "pəsɪfɪk", "Please give me a specific answer by Friday."),
    ("library", "laɪbɛɹi", "The library opens early on weekdays."),
    ("mischievous", "mɪstʃiviəs", "The mischievous cat knocked the cup over."),
    ("ask", "æks", "Remember to ask the driver for a receipt."),
]
YEARS = [("1998", "The bridge was finished in {}."), ("2019", "Sales doubled in {} after the redesign."),
         ("1874", "The museum first opened in {}."), ("2031", "Our contract ends in {}.")]
VOICES = ["Microsoft David Desktop", "Microsoft Zira Desktop"]


def tts(path: Path, ssml_body: str, voice: str) -> bool:
    if path.exists():
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    ssml = f"<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>{ssml_body}</speak>"
    ps = path.with_suffix(".ps1")
    ps.write_text("\n".join([
        "Add-Type -AssemblyName System.Speech",
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
        f"$s.SelectVoice('{voice}')",
        f"$s.SetOutputToWaveFile('{path}')",
        f"$s.SpeakSsml(@'\n{ssml}\n'@)",
        "$s.Dispose()"]), encoding="utf-8-sig")
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps)],
                       capture_output=True, text=True)
    return r.returncode == 0 and path.exists()


def suite_voiceover_tts() -> dict | None:
    from audio_ears.pipeline import analyze_validation

    if sys.platform != "win32":
        return None
    script = " ".join([s for _, _, s in PRON] + [t.format(y) for y, t in YEARS])
    planted = " ".join([s.replace(w, f"<phoneme alphabet='ipa' ph='{ipa}'>{w}</phoneme>", 1) for w, ipa, s in PRON]
                       + [t.format(f"<say-as interpret-as='characters'>{y}</say-as>") for y, t in YEARS])
    cases = []
    for v in VOICES:
        short = v.split()[1].lower()
        files = {"clean": WORK / "audio" / f"tts_{short}_clean.wav", "planted": WORK / "audio" / f"tts_{short}_planted.wav"}
        if not (tts(files["clean"], script, v) and tts(files["planted"], planted, v)):
            log(f"Windows voice {v} unavailable; skipped")
            continue

        def run(files=files):
            out = {}
            for name, f in files.items():
                _, r = analyze_validation(f, script=script, language="en", log=quiet)
                out[name] = [{k: i[k] for k in ("check", "severity", "text", "time")} for i in r["issues"]]
                out[name + "_score"] = r["score"]
            return out

        res = cached_case(f"tts_{short}", run)
        for w, _, _ in PRON:
            # caught by the sound check, or by the script check when the transcriber wrote what it
            # heard ("ask" → "axe"): either way the report names the word
            hit = [i for i in res["planted"] if matches(i, "pronunciation", w) or matches(i, "script", w)]
            false = [i for i in res["clean"] if (matches(i, "pronunciation", w) or matches(i, "script", w))
                     and i["severity"] != "nice"]
            cases.append({"voice": short, "kind": "pronunciation", "target": w, "caught": bool(hit),
                          "severity": hit[0]["severity"] if hit else None, "flagged_when_right": bool(false)})
        for y, _ in YEARS:
            hit = [i for i in res["planted"] if matches(i, "reading", y)]
            false = [i for i in res["clean"] if matches(i, "reading", y) and i["severity"] != "nice"]
            cases.append({"voice": short, "kind": "reading", "target": y, "caught": bool(hit),
                          "severity": hit[0]["severity"] if hit else None, "flagged_when_right": bool(false)})
        others = [f"{i['check']}: {i['text']}" for i in serious(res["clean"])]
        cases.append({"voice": short, "kind": "clean_other_flags", "flags": others, "score": res["clean_score"]})
        log(f"{short}: " + ", ".join(f"{c['target']} {'✓' if c['caught'] else '✗'}"
                                     for c in cases if c.get("voice") == short and "target" in c))
    return {"cases": cases}


# --------------------------------------------------------------------------- singing

N_SONGS = 16


def suite_singing() -> dict:
    from audio_ears import singing as sg
    from tests.synth import song, sung

    chords = ("C", "G", "Am", "F")
    tones = {"C": (64, 67, 72), "G": (62, 71, 67), "Am": (64, 69, 72), "F": (65, 69, 72)}
    off_key = {"C": 66, "G": 68, "Am": 70, "F": 61}  # F#, G#, A#, C#: outside C major, not in the chord
    cases = []
    for k in range(N_SONGS):
        def run(k=k):
            rng = random.Random(SEED + 10 + k)
            plants = [] if k < 4 else rng.sample(["sharp", "off_key", "late"], rng.randint(1, 3))
            bars = {p: b for p, b in zip(plants, rng.sample(range(1, 7), len(plants)))}
            cents = rng.choice([-1, 1]) * rng.randint(30, 50)
            late = rng.uniform(0.11, 0.13)
            notes = []
            for bar in range(8):
                shift = late if bars.get("late") == bar else 0.0
                for j, m in enumerate(tones[chords[bar % 4]]):
                    c = cents if (bars.get("sharp") == bar and j == 1) else 0
                    if bars.get("off_key") == bar and j == 1:
                        m = off_key[chords[bar % 4]]
                    notes.append((m, bar * 2.0 + j * 0.5 + shift, 0.45, c))
            backing = song(chords=chords, bpm=120, bars=8, seed=k) * 0.5
            vocal = sung(notes, total=len(backing) / 44100, vibrato=rng.uniform(0.15, 0.35), seed=k)[: len(backing)] * 0.8
            issues, _ = sg.judge(sg.measure(vocal, backing, 44100, log=quiet))
            return {"plants": {p: {"bar": b, "time": b * 2.0 + (0.5 if p != "late" else 0.0)} for p, b in bars.items()},
                    "cents": cents, "late_s": round(late, 3),
                    "issues": [{k2: i[k2] for k2 in ("check", "severity", "text", "time")} for i in issues]}

        res = cached_case(f"song{k:02d}", run)
        found = {"sharp": "pitch", "off_key": "key", "late": "timing"}
        row = {"song": k, "plants": list(res["plants"]), "caught": [], "false": []}
        used = []
        for p, info in res["plants"].items():
            t0 = info["time"]
            hit = [i for i in res["issues"] if i["check"] == found[p] and i.get("time") is not None
                   and t0 - 0.3 <= i["time"] <= t0 + 1.6]
            if hit:
                row["caught"].append(p)
                used += hit
        row["false"] = [f"{i['check']}: {i['text']}" for i in res["issues"] if i not in used]
        cases.append(row)
        log(f"song {k}: planted {row['plants'] or 'nothing'} → caught {row['caught']} · other flags {len(row['false'])}")
    return {"cases": cases}


# --------------------------------------------------------------------------- long real speech


def suite_long() -> dict:
    from audio_ears.pipeline import analyze_study

    f = download(JFK_URL, DATA / "jfk" / "jfk_rice_1962.ogg")

    def run():
        os.environ["AUDIO_EARS_CACHE"] = str(WORK / "cache_long")
        (a, st), secs = timed(analyze_study, f, log=quiet)
        (_, _), again = timed(analyze_study, f, log=quiet)  # same cache: the "ask again" time
        return {"audio_s": a["duration"], "seconds_first": secs, "seconds_cached": again,
                "words": a["words"], "sound_breaks": sum(p["kind"] == "sound" for p in a["pauses"]),
                "dead_air": sum(p["kind"] == "dead_air" and p["position"] == "middle" for p in a["pauses"])}

    os.environ["AUDIO_EARS_CACHE"] = str(WORK / "cache_long")
    res = cached_case("long_jfk", run)
    os.environ["AUDIO_EARS_CACHE"] = str(WORK / "cache")
    log(f"JFK speech {res['audio_s'] / 60:.1f} min: first run {res['seconds_first']:.0f} s, "
        f"cached {res['seconds_cached']:.1f} s")
    return res


# --------------------------------------------------------------------------- report


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "–"


def gpu_name() -> str:
    from audio_ears.device import get_device

    d = get_device().to_dict()
    return d.get("name") or d.get("device", "cpu")


def write_report(r: dict) -> None:
    from audio_ears import __version__

    L = [f"# Benchmark results", "",
         f"Claude Ears {__version__} · {time.strftime('%Y-%m-%d')} · {gpu_name()} · "
         "produced by `uv run python benchmarks/run.py` (see that file for exactly how each case is built).", ""]
    if c := r.get("conversations"):
        L += ["## Conversations (real voices)",
              f"{c['conversations']} conversations ({c['audio_minutes']} min) built from LibriSpeech test-clean "
              "recordings of different people, 2–4 per conversation, taking turns with short gaps.", "",
              "| Measure | Result |", "|---|---|",
              f"| Word error rate (Whisper large-v3-turbo; case, punctuation and number format ignored) | "
              f"{100 * c['wer']:.1f}% of {c['words']} words |",
              f"| Number of speakers right | {pct(c['speaker_count_right'], c['conversations'])} "
              f"(by size: {', '.join(f'{n} people {v}' for n, v in c['speaker_count_by_n'].items())}) |",
              f"| Words given to the right speaker | {100 * c['speaker_word_accuracy']:.1f}% |",
              f"| Time to transcribe + identify speakers (first run, median) | "
              f"{c['seconds_per_audio_minute']:.0f} s per minute of audio |", ""]
    if v := r.get("voiceover"):
        cs = v["cases"]
        L += ["## Voiceover checks: real voices, planted mistakes",
              f"{len(cs)} clips of one LibriSpeech reader each (18–35 s, levelled to −14 LUFS). Each clip is "
              "checked three ways: against its true text (anything serious flagged here is a false alarm), "
              "against a script with one planted change, and as audio with one planted defect.", "",
              "| Planted mistake | Caught | Severity given |", "|---|---|---|"]
        for kind in SCRIPT_KINDS:
            rows = [x for x in cs if x["script_kind"] == kind]
            sev = ", ".join(sorted({x["script_severity"] for x in rows if x["script_severity"]}))
            L.append(f"| script: {kind.replace('_', ' ')} | {pct(sum(x['script_caught'] for x in rows), len(rows))} | {sev} |")
        for d in DEFECTS:
            rows = [x for x in cs if x["defect"] == d]
            if rows:
                sev = ", ".join(sorted({x["defect_severity"] for x in rows if x["defect_severity"]}))
                L.append(f"| audio: {d.replace('_', ' ')} | {pct(sum(x['defect_caught'] for x in rows), sum(x['defect_planted'] for x in rows))} | {sev} |")
        flags = [f for x in cs for f in x["clean_false_flags"]]
        L += ["", f"False alarms on the true text and clean audio: **{len(flags)} should/must-fix flags over "
                  f"{len(cs)} clips** ({sum(x['clean_nice'] for x in cs)} nice-to-fix notes, mostly “slightly dull”: "
                  "LibriSpeech is 16 kHz audio). Median clean score "
                  f"{int(np.median([x['clean_score'] for x in cs]))}/100."]
        if flags:
            L += ["", "<details><summary>What was flagged on clean clips</summary>", ""] + [f"- {f}" for f in flags] + ["", "</details>"]
        L.append("")
    if t := r.get("voiceover_tts"):
        cs = [x for x in t["cases"] if "target" in x]
        L += ["## Pronunciation and number readings (Windows voices, planted)",
              "The two built-in Windows voices read 11 sentences twice: correctly, and with planted mistakes "
              "(common mispronunciations given as IPA, years read digit by digit). None of these words or "
              "sentences were used while tuning the checks.", "",
              "| Planted mistake | Caught when wrong | Severity given | Flagged (should/must) when right |",
              "|---|---|---|---|"]
        for kind, name in (("pronunciation", "mispronounced word (sound check or transcript)"),
                           ("reading", "year read digit by digit")):
            rows = [x for x in cs if x["kind"] == kind]
            sev = ", ".join(sorted({x["severity"] for x in rows if x["severity"]}))
            L.append(f"| {name} | {pct(sum(x['caught'] for x in rows), len(rows))} | {sev} | "
                     f"{pct(sum(x['flagged_when_right'] for x in rows), len(rows))} |")
        other = [f for x in t["cases"] if x["kind"] == "clean_other_flags" for f in x["flags"]]
        L.append(f"\nOther should/must flags on the correctly read clips: {len(other)}"
                 + (f" ({'; '.join(other)})." if other else "."))
        missed = [f"{x['target']} ({x['voice']})" for x in cs if not x["caught"]]
        if missed:
            L.append(f"\nMissed: {', '.join(missed)}.")
        L.append("")
    if s := r.get("singing"):
        cs = s["cases"]
        planted = [p for x in cs for p in x["plants"]]
        L += ["## Singing (synthetic songs only)",
              f"{len(cs)} generated songs (a synthetic singer over piano, bass and drums, 120 BPM), 4 clean and "
              "12 with 1–3 planted mistakes. **No real songs are in this benchmark**, and the vocal and music are "
              "given as separate tracks, so voice separation isn't tested here. Treat this as a check that the "
              "logic works, not as accuracy on real music.", "",
              "| Planted mistake | Caught |", "|---|---|"]
        for p, name in (("sharp", "note 30–50 cents sharp or flat"), ("off_key", "note outside the key"),
                        ("late", "line 110–130 ms late")):
            L.append(f"| {name} | {pct(sum(p in x['caught'] for x in cs), planted.count(p))} |")
        L += ["", f"Other flags: {sum(len(x['false']) for x in cs)} across {len(cs)} songs "
                  f"({sum(len(x['false']) for x in cs[:4])} on the 4 clean songs).", ""]
    if g := r.get("long"):
        L += ["## Speed on a long real recording",
              f"JFK's Rice University speech (1962, public domain), {g['audio_s'] / 60:.1f} minutes: the full "
              f"study (transcript, speakers, emotion, voice, sounds) took **{g['seconds_first'] / 60:.1f} minutes** "
              f"the first time ({60 * g['seconds_first'] / g['audio_s']:.0f} s per minute of audio) and "
              f"{g['seconds_cached']:.1f} s when asked again. It found {g['sound_breaks']} breaks with no words but "
              f"loud sound (the crowd applauding) and {g['dead_air']} stretches of dead air.", ""]
    L += ["## What these numbers don't say",
          "- The voiceover benchmark plants one clear mistake at a time; real problems can be subtler or overlap.",
          "- LibriSpeech is clean read speech. Noisy, overlapping or accented conversation is harder, "
          "especially for counting speakers.",
          "- Emotion and tone are not benchmarked: the good labelled emotion datasets have licences that "
          "don't allow redistribution or commercial use.",
          "- Singing is measured on generated songs only (see above)."]
    (ROOT / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (ROOT / "results.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    log(f"Wrote {ROOT / 'RESULTS.md'}")


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", choices=["all", "conversations", "voiceover", "singing", "long"], default="all")
    args = ap.parse_args()
    os.environ["AUDIO_EARS_CACHE"] = str(WORK / "cache")
    prev = ROOT / "results.json"
    results = json.loads(prev.read_text(encoding="utf-8")) if prev.exists() else {}
    want = lambda s: args.suite in ("all", s)
    if want("conversations") or want("voiceover"):
        speakers = librispeech()
        names = sorted(speakers)
        rnd = random.Random(SEED)
        rnd.shuffle(names)
        conv_pool = {s: speakers[s] for s in names[:20]}
        vo_pool = {s: speakers[s] for s in names[20:]}
    if want("singing"):
        results["singing"] = suite_singing()
    if want("conversations"):
        results["conversations"] = suite_conversations(conv_pool)
    if want("voiceover"):
        results["voiceover"] = suite_voiceover_real(vo_pool)
        results["voiceover_tts"] = suite_voiceover_tts()
    if want("long"):
        results["long"] = suite_long()
    write_report(results)


if __name__ == "__main__":
    main()
