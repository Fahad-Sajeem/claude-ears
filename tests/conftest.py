"""Test media made on the fly with ffmpeg, so no audio files live in the repo."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")


def _ffmpeg(*args: str) -> None:
    subprocess.run([FFMPEG, "-v", "error", "-y", *args], check=True)


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIO_EARS_CACHE", str(tmp_path / "cache"))


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory) -> Path:
    """A folder of small test files: 440 Hz tone (A4), stereo, video, silent, broken."""
    d = tmp_path_factory.mktemp("media")
    sr = 48_000
    t = np.arange(int(sr * 2.0)) / sr
    tone = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)

    sf.write(d / "tone_48k_mono.wav", tone, sr)
    sf.write(d / "tone_48k_stereo.wav", np.stack([tone, tone * 0.5], axis=1), sr)
    sf.write(d / "silence.wav", np.zeros(sr, dtype=np.float32), sr)
    clipped = np.clip(tone * 3, -1, 1)
    sf.write(d / "clipped.wav", clipped, sr, subtype="FLOAT")
    (d / "broken.mp3").write_bytes(b"this is not audio" * 100)
    (d / "empty.wav").write_bytes(b"")

    if FFMPEG:
        _ffmpeg("-i", str(d / "tone_48k_mono.wav"), "-b:a", "128k", str(d / "tone.mp3"))
        _ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=3",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                str(d / "video_with_audio.mp4"))
        _ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(d / "video_no_audio.mp4"))
    return d
