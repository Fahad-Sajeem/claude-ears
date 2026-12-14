"""End-to-end validation: a Windows voice reads a known script (reading "2027" digit by
digit on purpose). Checked against the right script it must find no word problems but
flag the digit-by-digit year; against an altered script ("not" removed, a number
changed) it must catch each change. Windows-only and slow (loads the models).
"""

from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from audio_ears.pipeline import analyze_validation

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(sys.platform != "win32", reason="uses Windows text-to-speech voices"),
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]

SSML = ("In 2026 the team did not launch the probe. The budget grew by 12 percent to "
        "450 million dollars. The next window opens in "
        "<say-as interpret-as='characters'>2027</say-as>. Please do not miss it.")
SCRIPT = ("In 2026 the team did not launch the probe. The budget grew by 12% to $450 million. "
          "The next window opens in 2027. Please do not miss it.")
ALTERED = ("In 2026 the team did launch the probe. The budget grew by 15% to $450 million. "
           "The next window opens in 2027. Please do not miss it.")


@pytest.fixture(scope="module")
def voiceover(tmp_path_factory):
    d = tmp_path_factory.mktemp("validate")
    ssml = f"<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>{SSML}</speak>"
    script = ["Add-Type -AssemblyName System.Speech",
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
              "$s.SelectVoice('Microsoft Zira Desktop')",
              f"$s.SetOutputToWaveFile('{d / 'vo.wav'}')",
              f"$s.SpeakSsml(\"{ssml}\")",
              "$s.Dispose()"]
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "; ".join(script)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not (d / "vo.wav").exists():
        pytest.skip(f"Windows voices unavailable: {r.stderr.strip()[:200]}")
    return d


def run(d, script):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AUDIO_EARS_CACHE", str(d / "cache"))
        return analyze_validation(d / "vo.wav", script=script, language="en", log=lambda m: None)[1]


@pytest.fixture(scope="module")
def right(voiceover):
    return run(voiceover, SCRIPT)


@pytest.fixture(scope="module")
def altered(voiceover):
    return run(voiceover, ALTERED)


def test_right_script_matches(right):
    assert right["script"]["accuracy"] >= 0.95
    assert not [i for i in right["issues"] if i["check"] == "script" and i["severity"] != "nice"]
    # a clean voice reading its script: no word should sound off
    assert not [i for i in right["issues"] if i["check"] == "pronunciation" and i["severity"] != "nice"]
    assert right["pronunciation"]["score"] >= 0.9


def test_digit_by_digit_year_is_flagged(right):
    flagged = [i for i in right["issues"] if i["check"] == "reading" and "2027" in i["text"]]
    assert flagged and "digit by digit" in flagged[0]["text"]
    ok = {r["script"]: r for r in right["readings"]}
    assert ok["2026"]["problem"] is None


def test_altered_script_changes_are_caught(right, altered):
    musts = [i for i in altered["issues"] if i["severity"] == "must" and i["check"] == "script"]
    texts = " ".join(i["text"] for i in musts)
    assert "\"not\"" in texts  # said "not", script has none
    assert "15%" in texts and "12" in texts
    assert altered["score"] < right["score"]
    assert altered["verdict"] in ("needs fixes before publishing", "major problems")


def test_measurements_are_present(right):
    assert right["loudness"]["lufs"] is not None
    assert 2.0 <= right["naturalness"]["mos"] <= 5.0
    assert right["glitches"]["clipping"] == [] and right["glitches"]["clicks"] == []
