"""End-to-end tone test: one Windows voice reads the same sentence normally, higher,
quieter and faster, then a sentence with one strongly stressed word. The tool must
notice each change. Windows-only and slow (loads all models).
"""

from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from audio_ears.pipeline import analyze_tone

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(sys.platform != "win32", reason="uses Windows text-to-speech voices"),
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]

TEXT = "The weather report says it will rain again this afternoon."
CLIPS = [
    ("normal", TEXT),
    ("high", f"<prosody pitch='x-high'>{TEXT}</prosody>"),
    ("quiet", f"<prosody volume='x-soft'>{TEXT}</prosody>"),
    ("fast", f"<prosody rate='x-fast'>{TEXT}</prosody>"),
    ("stress", "I never said that she took <prosody volume='x-loud' pitch='x-high' rate='x-slow'>"
               "money</prosody> from the old wooden box."),
    ("normal2", TEXT),
]


@pytest.fixture(scope="module")
def tone_result(tmp_path_factory):
    d = tmp_path_factory.mktemp("tone")
    ssml = "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>{}</speak>"
    script = ["Add-Type -AssemblyName System.Speech",
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
              "$s.SelectVoice('Microsoft David Desktop')"]
    for name, body in CLIPS:
        script += [f"$s.SetOutputToWaveFile('{d / (name + '.wav')}')",
                   f"$s.SpeakSsml(\"{ssml.format(body)}\")"]
    script.append("$s.Dispose()")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "; ".join(script)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not (d / "normal2.wav").exists():
        pytest.skip(f"Windows voices unavailable: {r.stderr.strip()[:200]}")

    inputs, chain = [], ["anullsrc=r=22050:cl=mono:d=1.2,asplit=5" + "".join(f"[g{i}]" for i in range(5))]
    for i, (name, _) in enumerate(CLIPS):
        inputs += ["-i", str(d / f"{name}.wav")]
        chain.append(f"[{i}:a]aformat=sample_rates=22050:channel_layouts=mono[a{i}]")
    order = "".join(f"[a{i}]" + (f"[g{i}]" if i < 5 else "") for i in range(len(CLIPS)))
    chain.append(f"{order}concat=n=11:v=0:a=1")
    out = d / "prosody.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(chain), str(out)],
                   check=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AUDIO_EARS_CACHE", str(d / "cache"))
        return analyze_tone(out, num_speakers=1, log=lambda m: None)


def test_every_repeat_is_transcribed(tone_result):
    # Regression: Whisper's own VAD glued identical sentences together and skipped them.
    assert len(tone_result["sentences"]) == len(CLIPS)
    assert not tone_result["untranscribed"]


def test_one_tone_per_sentence(tone_result):
    assert len(tone_result["tones"]) == len(tone_result["sentences"])
    for t in tone_result["tones"]:
        assert t["emotion"] in {"angry", "disgusted", "fearful", "happy", "neutral", "sad",
                                "surprised", "unclear"}
        assert 0.0 <= t["energy"] <= 1.0


@pytest.mark.parametrize("index, note", [(1, "higher"), (2, "quieter"), (3, "faster")])
def test_voice_changes_are_noticed(tone_result, index, note):
    assert note in tone_result["tones"][index]["vs_usual"]


def test_normal_readings_have_no_changes(tone_result):
    for i in (0, 5):
        assert not tone_result["tones"][i]["vs_usual"]


def test_quiet_reading_has_lower_energy_than_fast(tone_result):
    tones = tone_result["tones"]
    assert tones[2]["energy"] < tones[3]["energy"]


def test_stressed_word_is_found(tone_result):
    assert any("money" in w.lower() for w in tone_result["tones"][4]["emphasis"])
