"""Whole validation pipeline in singing mode on a generated song with planted mistakes.

The voice/music separation step is replaced by the known vocal and backing tracks
(the separation model doesn't recognise the synthetic singer as a voice); everything
else runs for real. Slow: loads the speech models.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest
import soundfile as sf

from audio_ears import separate as sep
from audio_ears.pipeline import analyze_validation
from audio_ears.report import validation_report
from tests.test_singing_measure import SR, tracks

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    d = tmp_path_factory.mktemp("singing")
    vocal, backing = tracks(True)
    mix = vocal + backing
    sf.write(d / "song.wav", (mix / np.max(np.abs(mix)) * 0.8).astype(np.float32), SR)

    def fake_separate(prepared, log=print):
        import librosa

        paths = sep.stem_paths(prepared)
        scale = 0.8 / np.max(np.abs(mix))
        sf.write(paths["voice"], np.stack([vocal, vocal], 1) * scale, SR, subtype="FLOAT")
        sf.write(paths["music"], np.stack([backing, backing], 1) * scale, SR, subtype="FLOAT")
        v16 = librosa.resample(vocal * scale, orig_sr=SR, target_sr=16000)
        sf.write(paths["voice_16k"], v16.astype(np.float32), 16000, subtype="FLOAT")
        return paths

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AUDIO_EARS_CACHE", str(d / "cache"))
        mp.setattr(sep, "separate", fake_separate)
        return analyze_validation(d / "song.wav", mode="singing", language="en", log=lambda m: None)


def test_singing_issues_and_summary(result):
    a, r = result
    checks = {i["check"] for i in r["issues"]}
    assert {"pitch", "key", "timing"} <= checks, r["issues"]
    assert not checks & {"naturalness", "pronunciation", "reading"}
    s = r["singing"]
    assert s["key"] == "C major" and s["style"] == "pop" and s["steady_beat"]
    assert r["naturalness"] is None and r["pronunciation"] is None
    assert r["verdict"] != "major problems" and 60 <= r["score"] <= 95


def test_singing_report(result):
    a, r = result
    text = validation_report(a, r)
    assert "Singing: treated as pop / ballad" in text and "key C major" in text
    assert "held notes in tune" in text and "Naturalness" not in text
    assert "F#4 is outside C major" in text


def test_bad_style_or_key_is_refused(tmp_path):
    with pytest.raises(RuntimeError):
        analyze_validation(tmp_path / "x.wav", mode="singing", style="polka")
    with pytest.raises(RuntimeError):
        analyze_validation(tmp_path / "x.wav", mode="singing", key="H dorian")
