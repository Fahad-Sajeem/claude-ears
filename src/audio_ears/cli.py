"""Command line for testing without Claude.

    uv run audio-ears-cli info "my video.mp4"
    uv run audio-ears-cli info "song.mp3" --json
    uv run audio-ears-cli understand "talk.mp4"
    uv run audio-ears-cli study "talk.mp4"
    uv run audio-ears-cli validate "voiceover.wav" --script script.txt
    uv run audio-ears-cli validate "song.mp3" --mode singing --script lyrics.txt
    uv run audio-ears-cli device
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .device import get_device
from .media import MediaError, audio_stats, load_audio, prepare, SPEECH_SR


def _fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _device_line() -> str:
    d = get_device()
    if d.device == "cuda":
        return f"GPU: {d.name} ({d.vram_gb} GB) ✓"
    return f"GPU: not used, running on CPU ({d.note})" if d.note else "GPU: not used, running on CPU"


def cmd_info(args: argparse.Namespace) -> int:
    prepared = prepare(args.file)
    info = prepared.info
    stats = audio_stats(load_audio(prepared.speech_wav, sr=SPEECH_SR), SPEECH_SR)

    if args.json:
        print(json.dumps({**prepared.to_dict(), "stats": stats, "device": get_device().to_dict()},
                         indent=2, default=str))
        return 0

    a = info.audio_streams[0]
    lines = [
        f"File: {Path(info.path).name} ({info.kind}, {_fmt_size(info.size_bytes)})",
        f"Duration: {_fmt_duration(info.duration)}",
    ]
    if info.kind == "video" and info.video_size:
        fps = f" @ {info.video_fps:g} fps" if info.video_fps else ""
        lines.append(f"Video: {info.video_size[0]}x{info.video_size[1]}{fps}")
    ch = {1: "mono", 2: "stereo"}.get(a.channels, f"{a.channels} channels")
    extra = f" (+{len(info.audio_streams) - 1} more audio tracks, using the first)" if len(info.audio_streams) > 1 else ""
    lines.append(f"Audio: {a.codec}, {ch}, {a.sample_rate / 1000:g} kHz → converted OK{extra}")
    level = "silent!" if stats["is_silent"] else f"peak {stats['peak_dbfs']} dBFS, average {stats['rms_dbfs']} dBFS"
    lines.append(f"Level: {level}")
    if stats["clipped_samples"]:
        lines.append(f"Warning: {stats['clipped_samples']} clipped samples (distortion likely)")
    lines.append(f"Cache id: {prepared.file_id}")
    lines.append(_device_line())
    print("\n".join(lines))
    return 0


def _speech(args: argparse.Namespace) -> dict:
    from .pipeline import analyze_speech

    return analyze_speech(args.file, num_speakers=args.speakers, language=args.language,
                          refresh=args.refresh)


def cmd_transcribe(args: argparse.Namespace) -> int:
    from .pipeline import save_transcript_files
    from .report import transcript_text

    a = _speech(args)
    if args.json:
        print(json.dumps(a, indent=1, ensure_ascii=False))
        return 0
    print(transcript_text(a)[0] or "No speech detected.")
    files = save_transcript_files(a)
    print(f"\nSaved: {files['timed']}", file=sys.stderr)
    return 0


def _tone(args: argparse.Namespace) -> dict:
    from .pipeline import analyze_tone

    return analyze_tone(args.file, num_speakers=args.speakers, language=args.language,
                        refresh=args.refresh)


def _timing_note(a: dict) -> str:
    if a.get("from_cache"):
        return "[from cache]"
    t = a["timing"]
    if a.get("speech_from_cache"):
        parts = ["transcript + speakers from cache"]
    else:
        parts = [f"speech detection {t['vad_s']} s",
                 f"transcript + speakers {t['transcribe_and_speakers_s']} s (Whisper {a['whisper_model']})"]
    if a.get("tone_timing"):
        parts += [f"emotion {a['tone_timing']['emotion_s']} s", f"voice {a['tone_timing']['voice_s']} s"]
    return "[" + ", ".join(parts) + "]"


def cmd_understand(args: argparse.Namespace) -> int:
    from .pipeline import save_transcript_files
    from .report import understanding_report

    a = _speech(args) if args.no_tone else _tone(args)
    files = save_transcript_files(a)
    print(understanding_report(a, full_path=files["timed"]))
    print(f"\n{_timing_note(a)}", file=sys.stderr)
    return 0


def cmd_tone(args: argparse.Namespace) -> int:
    from .report import tone_timeline

    a = _tone(args)
    if args.json:
        print(json.dumps({k: a[k] for k in ("profiles", "baselines", "tones")}, indent=1, ensure_ascii=False))
    else:
        print(tone_timeline(a))
    print(f"\n{_timing_note(a)}", file=sys.stderr)
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    from .pipeline import analyze_study, save_study_files
    from .report import study_report

    a, st = analyze_study(args.file, num_speakers=args.speakers, language=args.language,
                          refresh=args.refresh)
    files = save_study_files(a, st)
    if args.json:
        print(json.dumps(st, indent=1, ensure_ascii=False, default=str))
    else:
        print(study_report(a, st, max_chars=None))
    print(f"\nSaved: {files['text']}\n{_timing_note(a)}", file=sys.stderr)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from .pipeline import analyze_validation, save_validation_files
    from .report import validation_report

    a, r = analyze_validation(args.file, script=args.script, mode=args.mode, target=args.target,
                              num_speakers=args.speakers, language=args.language, refresh=args.refresh,
                              style=args.style, key=args.key)
    files = save_validation_files(a, r)
    if args.json:
        print(json.dumps(r, indent=1, ensure_ascii=False, default=str))
    else:
        print(validation_report(a, r, max_chars=None))
    print(f"\nSaved: {files['text']}\n[checks {r['timing_s']} s]", file=sys.stderr)
    return 0


def cmd_sounds(args: argparse.Namespace) -> int:
    from .pipeline import analyze_sounds
    from .report import sounds_lines

    s = analyze_sounds(args.file, refresh=args.refresh)
    if args.json:
        print(json.dumps(s, indent=1, ensure_ascii=False))
    else:
        print("\n".join(sounds_lines(s)))
    note = "[from cache]" if s.get("from_cache") else f"[sounds and music {s['timing_s']} s]"
    print(f"\n{note}", file=sys.stderr)
    return 0


def _add_speech_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("file")
    p.add_argument("--speakers", type=int, default=None, help="number of speakers, if you know it")
    p.add_argument("--language", default=None, help="language code (e.g. en, ur); default: detect")
    p.add_argument("--refresh", action="store_true", help="ignore cached results")


def cmd_device(args: argparse.Namespace) -> int:
    d = get_device()
    if args.json:
        print(json.dumps(d.to_dict(), indent=2))
    else:
        print(_device_line())
        print(f"PyTorch {d.torch_version}, CUDA {d.cuda_version}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to a legacy code page; make ✓ and → print safely.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(prog="audio-ears-cli", description="Claude Ears: test the tool from a terminal.")
    parser.add_argument("--version", action="version", version=f"audio-ears {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="open a file and show its audio details")
    p_info.add_argument("file")
    p_info.add_argument("--json", action="store_true", help="machine-readable output")
    p_info.set_defaults(func=cmd_info)

    p_tr = sub.add_parser("transcribe", help="timestamped transcript with speakers")
    _add_speech_args(p_tr)
    p_tr.add_argument("--json", action="store_true", help="full machine-readable result")
    p_tr.set_defaults(func=cmd_transcribe)

    p_un = sub.add_parser("understand", help="overview + speakers + pauses + transcript + tone")
    _add_speech_args(p_un)
    p_un.add_argument("--no-tone", action="store_true", help="skip emotion/tone (faster)")
    p_un.set_defaults(func=cmd_understand)

    p_tone = sub.add_parser("tone", help="emotion and tone timeline per sentence")
    _add_speech_args(p_tone)
    p_tone.add_argument("--json", action="store_true", help="full machine-readable result")
    p_tone.set_defaults(func=cmd_tone)

    p_st = sub.add_parser("study", help="emotional arc, key moments, delivery per speaker, sections")
    _add_speech_args(p_st)
    p_st.add_argument("--json", action="store_true", help="full machine-readable result")
    p_st.set_defaults(func=cmd_study)

    p_val = sub.add_parser("validate", help="score a voiceover or song: script/lyrics, readings, pronunciation, "
                                            "tuning, timing, loudness, glitches, naturalness")
    _add_speech_args(p_val)
    p_val.add_argument("--script", default=None, help="script text or a path to a .txt file")
    p_val.add_argument("--target", default="youtube", help="loudness target (youtube, podcast, broadcast, …)")
    p_val.add_argument("--mode", default="speech", choices=["speech", "singing"], help="speech or singing")
    p_val.add_argument("--style", default="auto", help="singing style: auto, pop, rnb, rock, rap, jazz, classical, autotune")
    p_val.add_argument("--key", default=None, help='singing: the song\'s key, e.g. "A minor"')
    p_val.add_argument("--json", action="store_true", help="full machine-readable result")
    p_val.set_defaults(func=cmd_validate)

    p_snd = sub.add_parser("sounds", help="music (mood, key, tempo), sound events, noise, voice/music balance")
    p_snd.add_argument("file")
    p_snd.add_argument("--refresh", action="store_true", help="ignore cached results")
    p_snd.add_argument("--json", action="store_true", help="full machine-readable result")
    p_snd.set_defaults(func=cmd_sounds)

    p_dev = sub.add_parser("device", help="show whether the GPU is used")
    p_dev.add_argument("--json", action="store_true")
    p_dev.set_defaults(func=cmd_device)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (MediaError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
