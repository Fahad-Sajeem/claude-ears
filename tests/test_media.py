from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from audio_ears import cli
from audio_ears.media import (
    MUSIC_SR,
    SPEECH_SR,
    MediaError,
    audio_stats,
    file_fingerprint,
    load_audio,
    prepare,
    probe,
)

from .conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


def dominant_freq(audio: np.ndarray, sr: int) -> float:
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    return float(np.fft.rfftfreq(len(audio), 1 / sr)[np.argmax(spectrum)])


# ---------------------------------------------------------------- probe


def test_probe_audio_file(media_dir):
    info = probe(media_dir / "tone_48k_stereo.wav")
    assert info.kind == "audio"
    assert info.has_audio
    assert info.audio_streams[0].channels == 2
    assert info.audio_streams[0].sample_rate == 48_000
    assert info.duration == pytest.approx(2.0, abs=0.01)


def test_probe_video_file(media_dir):
    info = probe(media_dir / "video_with_audio.mp4")
    assert info.kind == "video"
    assert info.has_audio
    assert info.video_size == (320, 240)
    assert info.video_fps == pytest.approx(25)
    assert info.duration == pytest.approx(3.0, abs=0.1)


def test_probe_video_without_audio(media_dir):
    info = probe(media_dir / "video_no_audio.mp4")
    assert info.kind == "video"
    assert not info.has_audio


@pytest.mark.parametrize("name, message", [
    ("missing.wav", "not found"),
    ("empty.wav", "empty"),
    ("broken.mp3", "Can't read"),
])
def test_bad_files_give_clear_errors(media_dir, name, message):
    with pytest.raises(MediaError, match=message):
        probe(media_dir / name)


# ---------------------------------------------------------------- decoding


def test_load_resamples_and_keeps_pitch(media_dir):
    audio = load_audio(media_dir / "tone_48k_mono.wav", sr=SPEECH_SR)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert len(audio) == pytest.approx(2 * SPEECH_SR, abs=50)
    assert dominant_freq(audio, SPEECH_SR) == pytest.approx(440, abs=2)


@pytest.mark.parametrize("name", ["tone.mp3", "video_with_audio.mp4"])
def test_load_compressed_and_video(media_dir, name):
    audio = load_audio(media_dir / name, sr=SPEECH_SR)
    assert dominant_freq(audio, SPEECH_SR) == pytest.approx(440, abs=3)


def test_load_stereo_keeps_channels(media_dir):
    audio = load_audio(media_dir / "tone_48k_stereo.wav", sr=MUSIC_SR, mono=False)
    assert audio.shape[1] == 2
    # the right channel was written at half volume
    ratio = np.abs(audio[:, 1]).max() / np.abs(audio[:, 0]).max()
    assert ratio == pytest.approx(0.5, abs=0.02)


def test_load_part_of_file(media_dir):
    audio = load_audio(media_dir / "tone_48k_mono.wav", sr=SPEECH_SR, start=0.5, end=1.5)
    assert len(audio) == pytest.approx(SPEECH_SR, abs=50)


def test_load_video_without_audio_fails(media_dir):
    with pytest.raises(MediaError, match="no audio track"):
        load_audio(media_dir / "video_no_audio.mp4")


# ---------------------------------------------------------------- prepare + cache


def test_prepare_writes_both_formats_and_caches(media_dir, tmp_path):
    first = prepare(media_dir / "video_with_audio.mp4", cache_dir=tmp_path)
    speech, sr1 = sf.read(first.speech_wav)
    music, sr2 = sf.read(first.music_wav)
    assert (sr1, speech.ndim) == (SPEECH_SR, 1)
    assert sr2 == MUSIC_SR

    mtime = first.speech_wav.stat().st_mtime_ns
    second = prepare(media_dir / "video_with_audio.mp4", cache_dir=tmp_path)
    assert second.file_id == first.file_id
    assert second.speech_wav.stat().st_mtime_ns == mtime  # reused, not rewritten


def test_fingerprint_differs_between_files(media_dir):
    assert file_fingerprint(media_dir / "tone.mp3") != file_fingerprint(media_dir / "silence.wav")


# ---------------------------------------------------------------- stats


def test_stats_detect_silence_and_clipping(media_dir):
    silent = audio_stats(load_audio(media_dir / "silence.wav"), SPEECH_SR)
    assert silent["is_silent"]

    clipped = load_audio(media_dir / "clipped.wav", sr=48_000)
    assert audio_stats(clipped, 48_000)["clipped_samples"] > 1000

    clean = audio_stats(load_audio(media_dir / "tone_48k_mono.wav", sr=48_000), 48_000)
    assert clean["clipped_samples"] == 0
    assert clean["peak_dbfs"] == pytest.approx(-6.0, abs=0.2)


# ---------------------------------------------------------------- CLI


def test_cli_info_video(media_dir, capsys):
    assert cli.main(["info", str(media_dir / "video_with_audio.mp4")]) == 0
    out = capsys.readouterr().out
    assert "(video," in out
    assert "Duration: 0:03" in out
    assert "converted OK" in out


def test_cli_reports_errors(media_dir, capsys):
    assert cli.main(["info", str(media_dir / "video_no_audio.mp4")]) == 2
    assert "no audio track" in capsys.readouterr().err
