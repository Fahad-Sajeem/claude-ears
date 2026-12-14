"""End-to-end: real models on a conversation spoken by two Windows voices.

Slow (loads Whisper and the speaker model) and Windows-only, because the speech is
made with the built-in Windows text-to-speech voices. Skip with: pytest -m "not models"
"""

from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from audio_ears.pipeline import analyze_speech
from audio_ears.report import transcript_lines

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(sys.platform != "win32", reason="uses Windows text-to-speech voices"),
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]

LINES = [
    ("Microsoft David Desktop", "Welcome back to the show. Today we are talking about how sound works."),
    ("Microsoft Zira Desktop", "Thanks for having me. It is great to be here."),
    ("Microsoft David Desktop", "So tell me, what changed that night?"),
    ("Microsoft Zira Desktop", "Everything changed. We finally heard the recording."),
]
GAPS = [1.2, 2.5, 4.5]  # silence inserted after lines 1, 2, 3


@pytest.fixture(scope="module")
def conversation(tmp_path_factory):
    d = tmp_path_factory.mktemp("conv")
    script = ["Add-Type -AssemblyName System.Speech",
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer"]
    for i, (voice, text) in enumerate(LINES):
        script += [f"$s.SelectVoice('{voice}')", f"$s.SetOutputToWaveFile('{d / f'l{i}.wav'}')",
                   f"$s.Speak('{text}')"]
    script.append("$s.Dispose()")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "; ".join(script)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not (d / "l3.wav").exists():
        pytest.skip(f"Windows voices unavailable: {r.stderr.strip()[:200]}")

    inputs, chain = [], []
    for i in range(len(LINES)):
        inputs += ["-i", str(d / f"l{i}.wav")]
        chain.append(f"[{i}:a]aformat=sample_rates=22050:channel_layouts=mono[a{i}]")
    for j, g in enumerate(GAPS):
        chain.append(f"anullsrc=r=22050:cl=mono:d={g}[g{j}]")
    order = "".join(f"[a{i}]" + (f"[g{i}]" if i < len(GAPS) else "") for i in range(len(LINES)))
    chain.append(f"{order}concat=n={len(LINES) + len(GAPS)}:v=0:a=1")
    out = d / "conversation.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(chain), str(out)],
                   check=True)
    return out


@pytest.fixture(scope="module")
def shared_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("cache")


@pytest.fixture(scope="module")
def analysis(conversation, shared_cache):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AUDIO_EARS_CACHE", str(shared_cache))
        return analyze_speech(conversation, log=lambda m: None)


def test_transcript_words(analysis):
    text = " ".join(s["text"] for s in analysis["sentences"]).lower()
    for phrase in ["welcome back to the show", "how sound works", "thanks for having me",
                   "what changed that night", "heard the recording"]:
        assert phrase in text
    assert analysis["language"] == "en"


def test_two_speakers_in_the_right_order(analysis):
    assert len(analysis["speakers"]) == 2
    by_line = []
    for s in analysis["sentences"]:
        if not by_line or by_line[-1] != s["speaker"]:
            by_line.append(s["speaker"])
    assert by_line == ["A", "B", "A", "B"]


def test_planned_gaps_are_found(analysis):
    middle = [p for p in analysis["pauses"] if p["position"] == "middle"]
    kinds = sorted(p["kind"] for p in middle)
    # TTS clips add a little silence of their own, so gaps measure a bit longer
    assert "long" in kinds and "dead_air" in kinds
    longest = max(middle, key=lambda p: p["duration"])
    assert 4.4 <= longest["duration"] <= 6.0


def test_dead_air_shown_before_the_last_answer(analysis):
    lines = transcript_lines(analysis)
    i = next(n for n, line in enumerate(lines) if "dead air" in line)
    assert "everything changed" in lines[i + 1].lower()


def test_second_run_uses_cache(conversation, analysis, shared_cache, monkeypatch):
    monkeypatch.setenv("AUDIO_EARS_CACHE", str(shared_cache))
    again = analyze_speech(conversation, log=lambda m: None)
    assert again["from_cache"] is True
    assert again["sentences"] == analysis["sentences"]
