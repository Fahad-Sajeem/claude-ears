"""Demo: make a few audio files and show what Claude Ears reports about each.

    uv run python scripts/demo.py           # build the demo files, print every report
    uv run python scripts/demo.py --save    # also rewrite examples/*.md (the reports in the README)

Files (written to demo/, which git ignores):
  podcast.wav          two hosts open a show over a music bed (Windows voices; Windows only)
  voiceover.wav        an ad read with planted mistakes, checked against voiceover_script.txt
  jfk_rice_1962.ogg    JFK's 1962 "We choose to go to the Moon" speech (public domain,
                       JFK Library via Wikimedia Commons), downloaded once (17 MB)

The first run takes about 10 minutes (models load, the speech is 17 minutes long); later
runs use the cache and take seconds.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "demo"
EXAMPLES = REPO / "examples"
sys.path.insert(0, str(REPO))

from benchmarks.run import JFK_URL, download, tts  # noqa: E402

PODCAST = [  # (voice, SSML)
    ("Microsoft Zira Desktop",
     "<prosody rate='+10%' pitch='+15%'>Welcome back to Signal and Noise!</prosody> "
     "I'm so glad you're here, because today's episode is a big one."),
    ("Microsoft David Desktop",
     "Thanks, it's great to be here. <break time='700ms'/> "
     "<prosody rate='-15%'>Honestly, I almost didn't make it.</prosody> The trains were a mess this morning."),
    ("Microsoft Zira Desktop", "Wait, really? <prosody pitch='+20%'>Again?</prosody>"),
    ("Microsoft David Desktop",
     "<prosody volume='loud' rate='+15%'>Third time this week!</prosody> "
     "<break time='1200ms'/> <prosody rate='-10%' volume='soft'>Anyway. Let's talk about sleep.</prosody>"),
    ("Microsoft Zira Desktop",
     "Right. So the question we got from so many of you is simple: how much sleep do we actually need?"),
]

SCRIPT = ("Meet Orbit, the planner that works offline. It does not need an internet connection. "
          "Orbit costs $4.99 a month, 30% less than last year. New features arrive every Wednesday, "
          "and version 3 launches in 2027. Try Orbit free for 14 days.")
SPOKEN = ("Meet Orbit, the planner that works offline. It does need an internet connection. "
          "Orbit costs $4.99 a month, 40% less than last year. New features arrive every "
          "<phoneme alphabet='ipa' ph='wɛdnɛsdeɪ'>Wednesday</phoneme>, and version 3 launches in "
          "<say-as interpret-as='characters'>2027</say-as>. Try Orbit free for 14 days.")


def make_podcast() -> Path:
    out = DEMO / "podcast.wav"
    if out.exists():
        return out
    parts = []
    for k, (voice, ssml) in enumerate(PODCAST):
        f = DEMO / "parts" / f"podcast_{k}.wav"
        if not tts(f, ssml, voice):
            raise SystemExit("The Windows voices are needed for the podcast demo.")
        y, sr = sf.read(f, dtype="float32")
        parts += [y, np.zeros(int(0.45 * sr), np.float32)]
    voice = np.concatenate(parts)
    from tests.synth import song  # a generated piano/bass/drums bed under the opening
    bed = song(chords=("C", "G", "Am", "F"), bpm=110, bars=6, sr=sr)[: int(14 * sr)]
    bed *= np.minimum(1.0, np.linspace(14, 0, len(bed)) / 2)  # fade out over the last 2 s
    voice[: len(bed)] += 0.12 * bed
    sf.write(out, voice / max(1.0, np.abs(voice).max() / 0.95), sr)
    return out


def make_voiceover() -> Path:
    out = DEMO / "voiceover.wav"
    (DEMO / "voiceover_script.txt").write_text(SCRIPT, encoding="utf-8")
    if out.exists():
        return out
    raw = DEMO / "parts" / "voiceover_raw.wav"
    if not tts(raw, SPOKEN, "Microsoft Zira Desktop"):
        raise SystemExit("The Windows voices are needed for the voiceover demo.")
    y, sr = sf.read(raw, dtype="float32")
    y = y * 0.9
    click = int(sr * 6.2)  # a bad edit: a click in the middle of a word
    y[click] += 0.7
    y[click + 1] -= 0.5
    sf.write(out, y, sr)
    return out


def scrub(text: str) -> str:
    """Reports end with where the full version was saved: keep that path relative."""
    return text.replace(str(REPO) + "\\", "").replace(str(REPO) + "/", "").replace(str(REPO), ".")


def reports(save: bool) -> None:
    from audio_ears.pipeline import (analyze_sounds, analyze_study, analyze_tone, analyze_validation,
                                     save_study_files, save_transcript_files, save_validation_files)
    from audio_ears.report import sounds_lines, study_report, understanding_report, validation_report

    quiet = lambda m: print("  ·", m, file=sys.stderr, flush=True)
    DEMO.mkdir(exist_ok=True)
    podcast, voiceover = make_podcast(), make_voiceover()
    jfk = download(JFK_URL, DEMO / "jfk_rice_1962.ogg")

    out = {}
    a = analyze_tone(podcast, log=quiet)
    out["podcast_understand"] = ("understand_audio on demo/podcast.wav",
                                 understanding_report(a, full_path=save_transcript_files(a)["timed"]))
    out["podcast_sounds"] = ("get_sounds on demo/podcast.wav", "\n".join(sounds_lines(analyze_sounds(podcast, log=quiet))))
    a, r = analyze_validation(voiceover, script=str(DEMO / "voiceover_script.txt"), log=quiet)
    out["voiceover_validate"] = ("validate_audio on demo/voiceover.wav with script demo/voiceover_script.txt",
                                 validation_report(a, r, full_path=save_validation_files(a, r)["text"]))
    a, st = analyze_study(jfk, log=quiet)
    out["jfk_study"] = ("study_audio on JFK's 1962 Rice University speech (public domain)",
                        study_report(a, st, full_path=save_study_files(a, st)["text"]))
    a = analyze_tone(jfk, log=quiet)
    out["jfk_understand"] = ("understand_audio on the same speech (report shortened to 6000 characters)",
                             understanding_report(a, max_chars=6000, full_path=save_transcript_files(a)["timed"]))

    for name, (title, text) in out.items():
        text = scrub(text)
        print(f"\n{'=' * 80}\n{title}\n{'=' * 80}\n{text}")
        if save:
            EXAMPLES.mkdir(exist_ok=True)
            (EXAMPLES / f"{name}.md").write_text(
                f"# {title}\n\nExactly what Claude receives from the tool, made by `scripts/demo.py`.\n\n"
                f"```text\n{text}\n```\n", encoding="utf-8")
    if save:
        (EXAMPLES / "voiceover_script.txt").write_text(SCRIPT + "\n", encoding="utf-8")
        print(f"\nSaved to {EXAMPLES}")


def main() -> None:
    warnings.filterwarnings("ignore")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Build demo files and show the reports.")
    ap.add_argument("--save", action="store_true", help="rewrite examples/*.md")
    reports(ap.parse_args().save)


if __name__ == "__main__":
    main()
