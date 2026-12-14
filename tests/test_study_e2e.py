"""End-to-end study test: one Windows voice reads four sentences softly and slowly, pauses
for 2.5 s, then reads four sentences loud, high and fast. The study must see the energy
build, the pause, and put the peak in the second half. Windows-only and slow.
"""

from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from audio_ears.pipeline import analyze_study
from audio_ears.report import study_report

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(sys.platform != "win32", reason="uses Windows text-to-speech voices"),
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]

CALM = ["The morning was quiet and grey over the harbour.",
        "A few boats rocked slowly against the old wooden pier.",
        "Nobody seemed to be in any hurry at all that day.",
        "Even the gulls sat still along the rusty railings."]
LOUD = ["Then the alarm went off across the whole town!",
        "People ran out of their houses shouting to each other!",
        "The fishermen jumped into their boats right away!",
        "Within minutes the entire harbour was wide awake!"]


@pytest.fixture(scope="module")
def studied(tmp_path_factory):
    d = tmp_path_factory.mktemp("study")
    ssml = "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>{}</speak>"
    calm = "".join(f"<prosody volume='x-soft' rate='slow' pitch='low'>{t}</prosody><break time='600ms'/>"
                   for t in CALM)
    loud = "".join(f"<prosody volume='x-loud' rate='fast' pitch='x-high'>{t}</prosody><break time='400ms'/>"
                   for t in LOUD)
    body = calm + "<break time='2500ms'/>" + loud
    script = ["Add-Type -AssemblyName System.Speech",
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
              "$s.SelectVoice('Microsoft David Desktop')",
              f"$s.SetOutputToWaveFile('{d / 'story.wav'}')",
              f"$s.SpeakSsml(\"{ssml.format(body)}\")",
              "$s.Dispose()"]
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "; ".join(script)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not (d / "story.wav").exists():
        pytest.skip(f"Windows voices unavailable: {r.stderr.strip()[:200]}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AUDIO_EARS_CACHE", str(d / "cache"))
        return analyze_study(d / "story.wav", num_speakers=1, log=lambda m: None)


def test_energy_builds(studied):
    a, st = studied
    assert len(a["sentences"]) >= 6
    assert st["arc"]["energy_shape"] in ("builds up", "rises then falls")
    parts = [p["energy"] for p in st["arc"]["parts"]]
    assert parts[-1] > parts[0]


def test_peak_is_in_the_loud_half(studied):
    a, st = studied
    middle = (a["sentences"][0]["start"] + a["sentences"][-1]["end"]) / 2
    peaks = [m for m in st["moments"] if m["kind"] == "energy peak"]
    assert peaks and peaks[0]["time"] > middle


def test_pause_between_halves_is_found(studied):
    _, st = studied
    assert any(m["kind"] == "long pause" for m in st["moments"])


def test_report_reads(studied):
    a, st = studied
    text = study_report(a, st)
    for heading in ("Emotional arc", "Key moments", "How each speaker delivers", "Sections"):
        assert heading in text
