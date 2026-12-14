"""End-to-end: a Windows voice talking over a synthetic C-major song at 120 BPM.

Checks that music is found and described, the voice is separated from the music,
and the transcript (made from the clean voice) is still right. Windows-only, slow.
"""

from __future__ import annotations

import shutil
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from audio_ears.pipeline import analyze_sounds, analyze_speech

from .synth import song

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(sys.platform != "win32", reason="uses Windows text-to-speech voices"),
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]

SR = 44100
LINE = "Welcome to the science hour. Tonight we look at how meteors light up the sky."
INTRO = 5.0  # seconds of music before the voice starts


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    import librosa

    d = tmp_path_factory.mktemp("mix")
    voice_wav = d / "voice.wav"
    script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              f"$s.SelectVoice('Microsoft David Desktop'); $s.SetOutputToWaveFile('{voice_wav}'); "
              f"$s.Speak('{LINE}'); $s.Dispose()")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True)
    if r.returncode != 0 or not voice_wav.exists():
        pytest.skip(f"Windows voices unavailable: {r.stderr.strip()[:200]}")

    voice, vsr = sf.read(voice_wav, dtype="float32")
    voice = librosa.resample(voice, orig_sr=vsr, target_sr=SR)
    voice = 0.5 * voice / np.max(np.abs(voice))
    total = int((INTRO + len(voice) / SR + 3.0) * SR)
    music = song(bars=12, bpm=120)
    music = np.tile(music, int(np.ceil(total / len(music))))[:total]
    # music at full level for the intro, then ducked under the voice (≈ 15 dB lower)
    gain = np.ones(total, dtype=np.float32)
    gain[int(INTRO * SR):] = 0.18
    mix = music * gain * 0.6
    start = int(INTRO * SR)
    mix[start:start + len(voice)] += voice
    out = d / "voice_over_music.wav"
    sf.write(out, mix, SR)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AUDIO_EARS_CACHE", str(d / "cache"))
        sounds = analyze_sounds(out, log=lambda m: None)
        speech = analyze_speech(out, log=lambda m: None)
    return sounds, speech


def test_music_is_found_and_described(mixed):
    sounds, _ = mixed
    assert sounds["music"], "no music found"
    first = sounds["music"][0]
    assert first["start"] < 1.5
    assert first["end"] > INTRO + 3  # music continues under the voice
    assert first["key"] in ("C major", "A minor")  # relative keys share the same notes
    assert first["tempo_bpm"] == pytest.approx(120, abs=4)
    assert "Piano" in first["instruments"] or "Keyboard" in " ".join(first["instruments"])


def test_voice_is_separated_and_used(mixed):
    sounds, speech = mixed
    assert sounds["separated"] and sounds["use_clean_voice"]
    assert speech["audio_source"] == "separated voice"


def test_transcript_from_clean_voice(mixed):
    _, speech = mixed
    text = " ".join(s["text"] for s in speech["sentences"]).lower()
    assert "science hour" in text
    assert "meteors light up the sky" in text
    assert speech["sentences"][0]["start"] == pytest.approx(INTRO, abs=0.7)


def test_balance_is_measured(mixed):
    sounds, _ = mixed
    gap = sounds["balance"]["median_gap_db"]
    assert gap is not None and gap > 6  # music was mixed about 15 dB under the voice
