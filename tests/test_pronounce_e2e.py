"""End-to-end pronunciation: a Windows voice reads a sentence with two words forced to a
wrong, spelled-out pronunciation ("Wednesday" with the d sounded, "comfor-TAY-ble").
The transcriber still writes the right words, so only the sound check can catch them.
Windows-only and slow (loads the models).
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

SCRIPT = ("On Wednesday the comfortable chair arrived at the old castle. "
          "Three friends thought it looked beautiful in the library.")
SSML = ("On <phoneme alphabet='ipa' ph='wɛdnɛsdeɪ'>Wednesday</phoneme> the "
        "<phoneme alphabet='ipa' ph='kʌmfɔɹteɪbəl'>comfortable</phoneme> chair arrived at the old castle. "
        "Three friends thought it looked beautiful in the library.")


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    d = tmp_path_factory.mktemp("pronounce")
    ssml = f"<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>{SSML}</speak>"
    ps = ["Add-Type -AssemblyName System.Speech",
          "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
          "$s.SelectVoice('Microsoft Zira Desktop')",
          f"$s.SetOutputToWaveFile('{d / 'vo.wav'}')",
          f"$s.SpeakSsml(\"{ssml}\")",
          "$s.Dispose()"]
    (d / "make.ps1").write_text("\n".join(ps), encoding="utf-8-sig")  # BOM: PowerShell reads IPA as UTF-8
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(d / "make.ps1")],
                       capture_output=True, text=True)
    if r.returncode != 0 or not (d / "vo.wav").exists():
        pytest.skip(f"Windows voices unavailable: {r.stderr.strip()[:200]}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AUDIO_EARS_CACHE", str(d / "cache"))
        return analyze_validation(d / "vo.wav", script=SCRIPT, language="en", log=lambda m: None)[1]


def test_words_still_match_the_script(result):
    assert result["script"]["accuracy"] == 1.0  # the transcriber can't tell


def test_mispronounced_words_are_flagged(result):
    flagged = {i["text"].split('"')[1].lower(): i for i in result["issues"] if i["check"] == "pronunciation"}
    assert "wednesday" in flagged and flagged["wednesday"]["severity"] == "should"
    assert "comfortable" in flagged
    assert set(flagged) <= {"wednesday", "comfortable"}, flagged


def test_pronunciation_summary(result):
    p = result["pronunciation"]
    assert p["words_checked"] >= 9 and p["not_checked"] == []
    good = [w for w in p["words"] if w["checked"] and w["word"].lower().strip(".") in ("castle", "library", "three")]
    assert good and all(w["score"] >= 0.9 for w in good)
