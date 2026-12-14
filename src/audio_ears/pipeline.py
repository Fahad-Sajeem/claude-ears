"""Run the analysis steps on a file, reusing cached results.

Every step's result is saved as JSON next to the converted audio in
.cache/<file id>/, so asking about the same file again is instant.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import soundfile as sf

from .media import PreparedAudio, prepare

SPEECH_VERSION = 5  # bump when the speech analysis output changes


def log_stderr(msg: str) -> None:
    # stdout is reserved for the MCP protocol, so progress goes to stderr
    print(msg, file=sys.stderr, flush=True)


def _cache_file(prepared: PreparedAudio, name: str) -> Path:
    return prepared.speech_wav.parent / name


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _json_default(o):
    """NumPy numbers/booleans/arrays → plain Python for JSON."""
    import numpy as np

    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


SOUNDS_VERSION = 2
SEPARATE_MIN_MUSIC = 5.0  # seconds of music before voice/music separation is worth it
CLEAN_VOICE_OVERLAP = 0.05  # use the separated voice when ≥ 5 % of speech has music under it


def analyze_sounds(file: str | os.PathLike, refresh: bool = False, log=log_stderr) -> dict:
    """Sound events, music regions with mood, voice/music separation, balance and noise."""
    import librosa
    import numpy as np

    from . import music as mus
    from . import sounds as snd
    from .cnn14 import SAMPLE_RATE
    from .separate import separate
    from .vad import speech_regions

    prepared = prepare(file)
    cache = _cache_file(prepared, f"sounds_v{SOUNDS_VERSION}.json")
    if not refresh and (cached := _load_json(cache)):
        cached["from_cache"] = True
        return cached

    t0 = time.perf_counter()
    mix, sr = sf.read(prepared.music_wav, dtype="float32", always_2d=True)
    mix = mix.mean(axis=1)
    duration = round(len(mix) / sr, 3)
    speech16, _ = sf.read(prepared.speech_wav, dtype="float32")
    regions = [{"start": r.start, "end": r.end} for r in speech_regions(speech16)]

    tagger = snd.Tagger(log=log)
    try:
        log("Listening for sounds and music…")
        probs = tagger.scan(librosa.resample(mix, orig_sr=sr, target_sr=SAMPLE_RATE, res_type="soxr_hq"))
        events = snd.find_events(probs, duration)
        music_regs = snd.music_regions(probs, duration)
        music_time = sum(m["end"] - m["start"] for m in music_regs)
        overlap = snd.speech_music_overlap(regions, music_regs)

        separated = music_time >= SEPARATE_MIN_MUSIC
        music_probs = probs
        if separated:
            tagger.close()  # free the GPU for Demucs
            stems = separate(prepared, log=log)
            tagger = snd.Tagger(log=lambda m: None)
            music_only, _ = sf.read(stems["music"], dtype="float32", always_2d=True)
            music_only = music_only.mean(axis=1)
            music_probs = tagger.scan(librosa.resample(music_only, orig_sr=sr, target_sr=SAMPLE_RATE,
                                                       res_type="soxr_hq"))
    finally:
        tagger.close()

    log("Describing music…")
    described = []
    if separated:
        voice, _ = sf.read(stems["voice"], dtype="float32", always_2d=True)
        voice = voice.mean(axis=1)
        voice16, _ = sf.read(stems["voice_16k"], dtype="float32")
        clean_regions = [{"start": r.start, "end": r.end} for r in speech_regions(voice16)]
        balance = mus.voice_music_balance(voice, music_only, sr, clean_regions, music_regions=music_regs)
        source = music_only
    else:
        balance = {"checked_seconds": 0, "median_gap_db": None, "problems": []}
        source = mix
    for m in music_regs:
        tags = snd.region_tags(music_probs, m["start"], m["end"])
        d = mus.describe_region(source, sr, tags, m["start"], m["end"])
        d["under_speech"] = snd.speech_music_overlap(regions, [m]) > 0 if regions else False
        described.append(d)

    data = {
        "duration": duration,
        "music": described,
        "music_time": round(music_time, 1),
        "speech_music_overlap": overlap,
        "events": events,
        "separated": separated,
        "use_clean_voice": separated and overlap >= CLEAN_VOICE_OVERLAP,
        "balance": balance,
        "noise": mus.noise_level(mix, sr, regions, music_regs),
        "timing_s": round(time.perf_counter() - t0, 1),
        "from_cache": False,
    }
    _save_json(cache, data)
    return data


def speech_audio_path(file: str | os.PathLike, log=log_stderr) -> tuple[Path, str, dict]:
    """The 16 kHz audio the speech steps should use: the separated voice when music
    plays under the speech, otherwise the original. Also returns the sound analysis."""
    from .separate import stem_paths

    prepared = prepare(file)
    sounds = analyze_sounds(file, log=log)
    if sounds.get("use_clean_voice"):
        voice16 = stem_paths(prepared)["voice_16k"]
        if voice16.exists():
            return voice16, "separated voice", sounds
    return prepared.speech_wav, "original", sounds


def analyze_speech(
    file: str | os.PathLike,
    num_speakers: int | None = None,
    language: str | None = None,
    refresh: bool = False,
    log=log_stderr,
) -> dict:
    """Speech regions + pauses + transcript + speakers for one file."""
    from .speakers import assign_speakers, speaker_stats
    from .transcribe import missed_speech, transcribe
    from .vad import find_pauses, mark_sound_gaps, speech_regions

    prepared = prepare(file)
    audio_path, source, sounds = speech_audio_path(file, log=log)
    wanted_model = os.environ.get("AUDIO_EARS_WHISPER_MODEL", "auto")
    key = (f"speech_v{SPEECH_VERSION}_{'voice' if source != 'original' else 'orig'}_{wanted_model}_"
           f"{language or 'auto'}_{num_speakers or 'auto'}.json")
    cache = _cache_file(prepared, key)
    if not refresh and (cached := _load_json(cache)):
        cached["from_cache"] = True
        cached["sounds"] = sounds
        return cached

    t0 = time.perf_counter()
    audio, _ = sf.read(audio_path, dtype="float32")
    duration = round(len(audio) / 16_000, 3)

    log("Finding speech…")
    regions = speech_regions(audio)
    pauses = mark_sound_gaps(find_pauses(regions, duration), regions, audio)
    t1 = time.perf_counter()

    missed: list[dict] = []
    if regions:
        result = transcribe(audio, language=language, regions=regions, log=log)
        sentences = assign_speakers(result.sentences, audio, num_speakers, log=log)
        lang, lang_p, model = result.language, result.language_probability, result.model
        n_words = len(result.words)
        missed = missed_speech(regions, result.words)
        if missed:
            log(f"Note: {len(missed)} stretch(es) of speech-like sound produced no words "
                "(could be mumbling, singing, another language or noise).")
    else:
        sentences, lang, lang_p, model, n_words = [], None, 0.0, None, 0
    t2 = time.perf_counter()

    speech_time = sum(r.duration for r in regions)
    data = {
        "file": prepared.info.path,
        "file_id": prepared.file_id,
        "kind": prepared.info.kind,
        "duration": duration,
        "audio_source": source,
        "audio_path": str(audio_path),
        "language": lang,
        "language_probability": lang_p,
        "whisper_model": model,
        "speech_time": round(speech_time, 2),
        "words": n_words,
        "words_per_minute": round(60 * n_words / speech_time) if speech_time > 0 else 0,
        "speakers": speaker_stats(sentences) if sentences else [],
        "sentences": [s.to_dict() for s in sentences],
        "speech_regions": [{"start": r.start, "end": r.end} for r in regions],
        "pauses": [p.to_dict() for p in pauses],
        "untranscribed": missed,
        "timing": {"vad_s": round(t1 - t0, 1), "transcribe_and_speakers_s": round(t2 - t1, 1)},
        "from_cache": False,
    }
    _save_json(cache, data)
    data["sounds"] = sounds
    return data


TONE_VERSION = 2


def analyze_tone(
    file: str | os.PathLike,
    num_speakers: int | None = None,
    language: str | None = None,
    refresh: bool = False,
    log=log_stderr,
) -> dict:
    """Speech analysis + emotion, voice measurements and tone for every sentence."""
    from . import emotion, prosody, tone

    speech = analyze_speech(file, num_speakers=num_speakers, language=language,
                            refresh=refresh, log=log)
    prepared = prepare(file)
    wanted_model = os.environ.get("AUDIO_EARS_WHISPER_MODEL", "auto")
    source = "voice" if speech.get("audio_source", "original") != "original" else "orig"
    key = (f"tone_v{TONE_VERSION}_s{SPEECH_VERSION}_{source}_{wanted_model}_{language or 'auto'}_"
           f"{num_speakers or 'auto'}.json")
    cache = _cache_file(prepared, key)
    if not refresh and (cached := _load_json(cache)):
        return {**speech, **cached, "from_cache": True}

    sentences = speech["sentences"]
    if not sentences:
        result = {"tones": [], "profiles": [], "baselines": {}, "tone_timing": {}}
        _save_json(cache, result)
        return {**speech, **result}

    t0 = time.perf_counter()
    # Pitch/loudness use the clean voice (no music under it), but emotion uses the
    # original: separation leaves small artifacts that the emotion model hears as a
    # tense voice (it drifted towards "disgusted" in tests).
    audio, _ = sf.read(speech.get("audio_path") or prepared.speech_wav, dtype="float32")
    original, _ = sf.read(prepared.speech_wav, dtype="float32")
    emotions = [e.to_dict() for e in emotion.score_sentences(sentences, original, log=log)]
    t1 = time.perf_counter()
    log("Measuring pitch, loudness and speed…")
    tr = prosody.track(audio)
    pros = prosody.measure(sentences, tr, speech["language"])
    baselines = prosody.speaker_baselines(sentences, pros)
    pros_d = [p.to_dict() for p in pros]
    tones = tone.build(sentences, emotions, pros_d, baselines)
    t2 = time.perf_counter()
    result = {
        "tones": tones,
        "profiles": tone.speaker_profiles(sentences, tones, baselines),
        "baselines": baselines,
        "tone_timing": {"emotion_s": round(t1 - t0, 1), "voice_s": round(t2 - t1, 1)},
    }
    _save_json(cache, result)
    return {**speech, **result, "from_cache": False, "speech_from_cache": speech.get("from_cache", False)}


def analyze_study(
    file: str | os.PathLike,
    num_speakers: int | None = None,
    language: str | None = None,
    refresh: bool = False,
    log=log_stderr,
) -> tuple[dict, dict]:
    """Tone analysis + the study built on it (emotional arc, key moments, delivery,
    sections). The study itself is quick arithmetic, so only the tone result is cached."""
    from . import study

    a = analyze_tone(file, num_speakers=num_speakers, language=language, refresh=refresh, log=log)
    return a, study.build(a)


NATURALNESS_VERSION = 1
PHONEMES_VERSION = 1
MODES = ("speech", "singing")
SINGING_VERSION = 1


def read_script(script: str | None) -> str | None:
    """The script itself, or the text of a .txt/.md file when a path is given."""
    if not script or not script.strip():
        return None
    candidate = script.strip().strip('"')
    if len(candidate) < 400 and "\n" not in candidate and os.path.isfile(candidate):
        return Path(candidate).read_text(encoding="utf-8-sig")
    return script


def measure_singing(file, prepared: PreparedAudio, refresh: bool = False, log=log_stderr) -> dict:
    """Pitch, key, beat and level measurements of a song (cached). The voice is always
    separated from the music first, even when there's little music (a cappella gives
    an empty backing track, and then key and tuning come from the voice)."""
    from . import singing as sg
    from .separate import separate

    cache = _cache_file(prepared, f"singing_v{SINGING_VERSION}.json")
    if not refresh and (cached := _load_json(cache)):
        return cached
    stems = separate(prepared, log=log)
    vocal, sr = sf.read(stems["voice"], dtype="float32", always_2d=True)
    backing, _ = sf.read(stems["music"], dtype="float32", always_2d=True)
    data = sg.measure(vocal.mean(axis=1), backing.mean(axis=1), sr, log=log)
    _save_json(cache, data)
    return data


def check_pronunciation(a: dict, prepared: PreparedAudio, pairs, source: str, refresh: bool = False,
                        log=log_stderr) -> dict:
    """Score each word's sounds. The phoneme reading of each sentence is cached; the
    scoring (which depends on the script) is quick and runs every time."""
    from . import pronounce as pr

    spans = [list(x) for x in pr.spans_for(a["sentences"], a["duration"])]
    cache = _cache_file(prepared, f"phonemes_v{PHONEMES_VERSION}_{source}.json")
    saved = None if refresh else _load_json(cache)
    if saved and saved.get("spans") == spans and saved.get("model") == pr.MODEL_REVISION:
        decoded = saved["decoded"]
    else:
        audio, _ = sf.read(a.get("audio_path") or prepared.speech_wav, dtype="float32")
        decoded = pr.decode_spans(audio, [tuple(x) for x in spans], log=log)
        _save_json(cache, {"spans": spans, "model": pr.MODEL_REVISION, "decoded": decoded})
    words = pr.score_words(pr.checkable_words(a, pairs), decoded, pr.dictionary(log=log))
    return {**pr.summary(words), "words": words}


def pronunciation_text(w: dict) -> str:
    probs = ", ".join(w["problems"][:4])
    return (f"\"{w['word'].strip('.,!?;:')}\" sounded off: heard /{w['heard']}/, expected /{w['expected']}/"
            f" ({probs})")


def analyze_validation(
    file: str | os.PathLike,
    script: str | None = None,
    mode: str = "speech",
    target: str = "youtube",
    num_speakers: int | None = None,
    language: str | None = None,
    refresh: bool = False,
    log=log_stderr,
    style: str = "auto",
    key: str | None = None,
) -> tuple[dict, dict]:
    """Check a voiceover or a song: script/lyrics match, number/acronym readings,
    pronunciation, loudness, noise, glitches, unclear words and naturalness (speech), or
    tuning, key, timing and vocal level (singing), summed up as a score out of 100."""
    from . import naturalness as nat
    from . import pronounce as pr
    from . import script as scr
    from . import validate as v
    from .transcribe import spoken_words

    from . import singing as sg

    if mode not in MODES:
        raise RuntimeError(f"unknown mode '{mode}'; use 'speech' or 'singing'")
    if style not in sg.STYLE_NAMES:
        raise RuntimeError(f"unknown style '{style}'; choose one of: {', '.join(sg.STYLE_NAMES)}")
    if key:
        try:
            sg.parse_key(key)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
    singing = mode == "singing"
    if target not in v.TARGETS:
        raise RuntimeError(f"unknown target '{target}'; choose one of: {', '.join(v.TARGETS)}")
    text = read_script(script)
    a = analyze_speech(file, num_speakers=num_speakers, language=language, refresh=refresh, log=log)
    prepared = prepare(file)
    t0 = time.perf_counter()
    issues: list[dict] = []

    full, sr = sf.read(prepared.music_wav, dtype="float32", always_2d=True)
    speech = a["speech_regions"]
    lv = v.loudness(full, sr, target)
    issues += v.loudness_issues(lv)
    noise = (a.get("sounds") or {}).get("noise", {})
    issues += v.noise_issues(noise)
    clips, clicks, drops = v.clipping(full, sr), v.clicks(full, sr), v.dropouts(full, sr, speech)
    top_hz = v.bandwidth(full, sr, speech)
    issues += v.glitch_issues(clips, clicks, drops, top_hz, a["duration"])
    if not text and not singing:  # with a script, differences already cover most unclear words
        issues += v.unclear_words(a["sentences"], a.get("untranscribed", []))

    source = "voice" if a.get("audio_source", "original") != "original" else "orig"
    rating, sing = None, None
    if singing:  # tuning, key, timing (the speech naturalness model doesn't apply to singing)
        measured = measure_singing(file, prepared, refresh, log)
        sing_issues, sing = sg.judge(measured, style=style, key=key)
        issues += sing_issues
    else:  # naturalness (cached: it needs a model)
        cache = _cache_file(prepared, f"naturalness_v{NATURALNESS_VERSION}_{source}.json")
        rating = None if refresh else _load_json(cache)
        if rating is None:
            voice, _ = sf.read(a.get("audio_path") or prepared.speech_wav, dtype="float32")
            rating = nat.rate(voice, speech, log=log)
            _save_json(cache, rating)
        issues += v.naturalness_issues(rating)

    match, readings = None, []
    if text:
        match = scr.compare(text, [w for s in a["sentences"] for w in s["words"]], a.get("language"))
        for d in match["differences"]:
            what = {"missing": f"missing: \"{d['script']}\"",
                    "extra": f"extra: \"{d['heard']}\"",
                    "changed": f"\"{d['script']}\" was said as \"{d['heard']}\""}[d["kind"]]
            unsure = d["heard_probability"] is not None and d["heard_probability"] < 0.6
            sev = d["severity"]
            if singing:  # sung words are much harder to transcribe: one step milder
                sev = {"must": "should", "should": "nice", "nice": "nice"}[sev]
            issues.append(v.issue("lyrics" if singing else "script", sev, what + f" ({d['reason']})"
                                  + (" · audio unclear here, may be the transcriber: listen to check" if unsure else ""),
                                  d["time"], d["end"], context=d["context"]))
        targets = scr.reading_targets(match["pairs"])
        if targets and (a.get("language") or "en") == "en" and not singing:
            audio16, _ = sf.read(a.get("audio_path") or prepared.speech_wav, dtype="float32")
            heard = spoken_words(audio16, [(t["start"], t["end"]) for t in targets], language="en", log=log)
            readings = [scr.judge_reading(t, h) for t, h in zip(targets, heard)]
            said = [(i["time"], i["end"]) for i in issues if i["check"] == "script" and i["time"] is not None]
            for r in readings:
                # a wrong value is already in the script differences; don't list it twice
                dup = any(t0 <= r["end"] and r["start"] <= (t1 or t0) for t0, t1 in said)
                if r["problem"] and not (dup and r["severity"] == "must"):
                    issues.append(v.issue("reading", r["severity"], f"{r['script']}: {r['problem']}",
                                          r["start"], r["end"]))
            styles: dict[str, set] = {}
            for r in readings:
                if r["kind"] == "acronym" and r["style"]:
                    styles.setdefault(r["norm"], set()).add(r["style"])
            for norm, st in styles.items():
                if len(st) > 1:
                    issues.append(v.issue("reading", "should", f"{norm.upper()} is read in different ways "
                                                               "(as a word and letter by letter)"))
    pron = None
    if (a.get("language") or "en") == "en" and a["sentences"] and not singing:
        pron = check_pronunciation(a, prepared, match["pairs"] if match else None, source, refresh, log)
        for w in pron["words"]:
            sev = pr.flag(w)
            if sev:
                issues.append(v.issue("pronunciation", sev, pronunciation_text(w), w["start"], w["end"]))
    if match:
        match = {k: val for k, val in match.items() if k != "pairs"}

    order = {"must": 0, "should": 1, "nice": 2}
    issues.sort(key=lambda i: (order[i["severity"]], i["time"] if i["time"] is not None else -1))
    points = v.score(issues)
    result = {
        "mode": mode, "target": target, "has_script": bool(text),
        "score": points, "verdict": v.verdict(points, issues),
        "issues": issues,
        "loudness": lv, "noise": noise, "bandwidth_hz": top_hz,
        "glitches": {"clipping": clips, "clicks": clicks, "dropouts": drops},
        "naturalness": rating, "script": match, "readings": readings,
        "pronunciation": pron, "singing": sing,
        "timing_s": round(time.perf_counter() - t0, 1),
    }
    return a, result


def save_validation_files(analysis: dict, result: dict) -> dict[str, str]:
    from .report import validation_report

    d = output_dir(analysis)
    txt, js = d / "validation.txt", d / "validation.json"
    txt.write_text(validation_report(analysis, result, max_chars=None), encoding="utf-8")
    _save_json(js, result)
    return {"text": str(txt), "json": str(js)}


def save_study_files(analysis: dict, st: dict) -> dict[str, str]:
    """Write the full study report as .txt and .json; return paths."""
    from .report import study_report

    d = output_dir(analysis)
    txt, js = d / "study.txt", d / "study.json"
    txt.write_text(study_report(analysis, st, max_chars=None), encoding="utf-8")
    _save_json(js, st)
    return {"text": str(txt), "json": str(js)}


def save_transcript_files(analysis: dict) -> dict[str, str]:
    """Write the full transcript as .txt (timed), .plain.txt and .json; return paths."""
    from .report import plain_transcript, understanding_report

    d = output_dir(analysis)
    timed = d / "transcript.txt"
    plain = d / "transcript.plain.txt"
    js = d / "transcript.json"
    timed.write_text(understanding_report(analysis, max_chars=10**9), encoding="utf-8")
    plain.write_text(plain_transcript(analysis), encoding="utf-8")
    _save_json(js, analysis)
    return {"timed": str(timed), "plain": str(plain), "json": str(js)}


def output_dir(analysis: dict) -> Path:
    """Folder for files written for the user (full transcripts, images, …)."""
    stem = Path(analysis["file"]).stem[:60]
    d = Path(__file__).resolve().parents[2] / "output" / f"{stem}-{analysis['file_id'][:8]}"
    d.mkdir(parents=True, exist_ok=True)
    return d
