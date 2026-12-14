"""Open any audio or video file and turn its sound into arrays the models can use.

Everything goes through ffmpeg/ffprobe, so any format ffmpeg reads works:
mp3, wav, m4a, aac, flac, ogg, opus, mp4, mov, mkv, webm, ...
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

# Sample rates the later steps need.
SPEECH_SR = 16_000  # Whisper, VAD, emotion, speaker and phoneme models
MUSIC_SR = 44_100  # Demucs separation, music analysis


class MediaError(Exception):
    """A file can't be used. The message is written for the user (and Claude) to read."""


# --------------------------------------------------------------------------- ffmpeg


def _find_tool(name: str) -> str:
    """Locate ffmpeg/ffprobe. AUDIO_EARS_FFMPEG_DIR overrides PATH."""
    custom_dir = os.environ.get("AUDIO_EARS_FFMPEG_DIR")
    if custom_dir:
        for candidate in (Path(custom_dir) / f"{name}.exe", Path(custom_dir) / name):
            if candidate.is_file():
                return str(candidate)
    found = shutil.which(name)
    if not found:
        raise MediaError(
            f"{name} was not found. Install ffmpeg (e.g. `winget install Gyan.FFmpeg`) "
            f"or set AUDIO_EARS_FFMPEG_DIR to the folder that contains {name}."
        )
    return found


def _run(cmd: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, capture_output=True, check=False)


# --------------------------------------------------------------------------- probing


@dataclass
class AudioStream:
    index: int
    codec: str
    sample_rate: int
    channels: int


@dataclass
class MediaInfo:
    path: str
    kind: str  # "audio" or "video"
    container: str
    duration: float  # seconds
    size_bytes: int
    audio_streams: list[AudioStream] = field(default_factory=list)
    video_size: tuple[int, int] | None = None
    video_fps: float | None = None

    @property
    def has_audio(self) -> bool:
        return bool(self.audio_streams)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["has_audio"] = self.has_audio
        return d


def _check_path(path: str | os.PathLike) -> Path:
    p = Path(path).expanduser()
    if not p.exists():
        raise MediaError(f"File not found: {p}")
    if not p.is_file():
        raise MediaError(f"Not a file: {p}")
    if p.stat().st_size == 0:
        raise MediaError(f"File is empty: {p}")
    return p.resolve()


def _parse_fps(rate: str | None) -> float | None:
    if not rate or rate in ("0/0", "0"):
        return None
    try:
        num, _, den = rate.partition("/")
        return round(float(num) / float(den or 1), 3)
    except (ValueError, ZeroDivisionError):
        return None


def probe(path: str | os.PathLike) -> MediaInfo:
    """Describe a media file: audio or video, duration, audio streams."""
    p = _check_path(path)
    result = _run(
        [_find_tool("ffprobe"), "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(p)]
    )
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip().splitlines()
        raise MediaError(
            f"Can't read {p.name}: not a supported audio/video file or it is damaged"
            + (f" ({detail[-1]})" if detail else "")
        )
    data = json.loads(result.stdout or b"{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    audio = [
        AudioStream(
            index=int(s.get("index", 0)),
            codec=s.get("codec_name", "unknown"),
            sample_rate=int(s.get("sample_rate", 0) or 0),
            channels=int(s.get("channels", 0) or 0),
        )
        for s in streams
        if s.get("codec_type") == "audio"
    ]
    # Cover art in mp3/m4a shows up as a one-frame "video" stream; ignore it.
    video = [
        s for s in streams
        if s.get("codec_type") == "video"
        and not (s.get("disposition") or {}).get("attached_pic")
    ]
    if not audio and not video:
        raise MediaError(f"{p.name} contains no audio or video streams.")

    duration = float(fmt.get("duration") or 0.0)
    if duration <= 0:  # some streams only report it per stream
        duration = max((float(s.get("duration") or 0) for s in streams), default=0.0)

    v = video[0] if video else None
    return MediaInfo(
        path=str(p),
        kind="video" if v else "audio",
        container=fmt.get("format_name", "unknown"),
        duration=round(duration, 3),
        size_bytes=p.stat().st_size,
        audio_streams=audio,
        video_size=(int(v["width"]), int(v["height"])) if v and v.get("width") else None,
        video_fps=_parse_fps(v.get("avg_frame_rate")) if v else None,
    )


# --------------------------------------------------------------------------- decoding


def load_audio(
    path: str | os.PathLike,
    sr: int = SPEECH_SR,
    mono: bool = True,
    start: float | None = None,
    end: float | None = None,
) -> np.ndarray:
    """Decode the first audio stream to float32 in [-1, 1].

    Returns shape (samples,) when mono, else (samples, channels).
    `start`/`end` (seconds) decode only part of the file.
    """
    info = probe(path)
    if not info.has_audio:
        raise MediaError(f"{Path(info.path).name} is a {info.kind} with no audio track.")
    channels = 1 if mono else max(1, min(info.audio_streams[0].channels, 2))

    cmd = [_find_tool("ffmpeg"), "-v", "error", "-nostdin"]
    if start is not None and start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", info.path]
    if end is not None:
        cmd += ["-t", f"{max(0.0, end - (start or 0.0)):.3f}"]
    cmd += ["-map", "0:a:0", "-vn", "-ac", str(channels), "-ar", str(sr),
            "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]

    result = _run(cmd)
    if result.returncode != 0:
        msg = result.stderr.decode(errors="replace").strip().splitlines()
        raise MediaError(f"Couldn't decode audio from {Path(info.path).name}: "
                         + (msg[-1] if msg else "ffmpeg failed"))
    audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if channels > 1:
        audio = audio.reshape(-1, channels)
    if audio.size == 0:
        raise MediaError(f"{Path(info.path).name} has an audio track but it decoded to nothing.")
    return audio


# --------------------------------------------------------------------------- preparing


def file_fingerprint(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    """Fast, stable id for a file: size + hashes of its start, middle and end.

    Hashing a multi-GB video fully would take long; this is enough to tell files apart
    and to notice when a file was replaced.
    """
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with p.open("rb") as f:
        for offset in sorted({0, max(0, size // 2 - chunk // 2), max(0, size - chunk)}):
            f.seek(offset)
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def default_cache_dir() -> Path:
    env = os.environ.get("AUDIO_EARS_CACHE")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / ".cache"


@dataclass
class PreparedAudio:
    info: MediaInfo
    file_id: str
    speech_wav: Path  # 16 kHz mono, for speech models
    music_wav: Path  # 44.1 kHz stereo (or mono if the source is mono), for separation/music

    def to_dict(self) -> dict:
        return {
            "file_id": self.file_id,
            "speech_wav": str(self.speech_wav),
            "music_wav": str(self.music_wav),
            "info": self.info.to_dict(),
        }


def prepare(path: str | os.PathLike, cache_dir: str | os.PathLike | None = None) -> PreparedAudio:
    """Extract and convert a file's audio once, then reuse it from the cache."""
    info = probe(path)
    if not info.has_audio:
        raise MediaError(f"{Path(info.path).name} is a {info.kind} with no audio track.")
    file_id = file_fingerprint(info.path)
    out_dir = Path(cache_dir) if cache_dir else default_cache_dir()
    out_dir = out_dir / file_id
    out_dir.mkdir(parents=True, exist_ok=True)

    speech_wav = out_dir / "speech_16k_mono.wav"
    music_wav = out_dir / "music_44k.wav"
    if not speech_wav.exists():
        _write_wav_atomic(speech_wav, load_audio(info.path, sr=SPEECH_SR, mono=True), SPEECH_SR)
    if not music_wav.exists():
        _write_wav_atomic(music_wav, load_audio(info.path, sr=MUSIC_SR, mono=False), MUSIC_SR)
    return PreparedAudio(info=info, file_id=file_id, speech_wav=speech_wav, music_wav=music_wav)


def _write_wav_atomic(target: Path, audio: np.ndarray, sr: int) -> None:
    tmp = target.with_suffix(".tmp.wav")
    sf.write(tmp, audio, sr, subtype="FLOAT")
    os.replace(tmp, target)


# --------------------------------------------------------------------------- quick stats


def audio_stats(audio: np.ndarray, sr: int) -> dict:
    """Basic facts about decoded audio: level, silence, clipping."""
    mono = audio if audio.ndim == 1 else audio.mean(axis=1)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0

    def db(x: float) -> float:
        return round(20 * np.log10(x), 1) if x > 0 else float("-inf")

    return {
        "duration": round(len(mono) / sr, 3),
        "peak_dbfs": db(peak),
        "rms_dbfs": db(rms),
        "is_silent": peak < 1e-4,
        "clipped_samples": int(np.sum(np.abs(audio) >= 0.999)),
    }
