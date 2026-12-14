"""Split audio into voice and everything else (music, effects, background) with Demucs.

Model: htdemucs (Meta, MIT License). It outputs drums/bass/other/vocals; we keep
"vocals" as the voice track and add the other three together as the music track.
Long files are processed in overlapping chunks, which fits a 4 GB GPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .device import free_gpu_memory, get_device
from .media import MUSIC_SR, SPEECH_SR, PreparedAudio

MODEL = "htdemucs"


def stem_paths(prepared: PreparedAudio) -> dict[str, Path]:
    d = prepared.speech_wav.parent
    return {"voice": d / "voice_44k.wav", "music": d / "music_only_44k.wav",
            "voice_16k": d / "voice_16k_mono.wav"}


def separate(prepared: PreparedAudio, log=print) -> dict[str, Path]:
    """Write voice/music stems next to the cached audio (once) and return their paths."""
    paths = stem_paths(prepared)
    if all(p.exists() for p in paths.values()):
        return paths

    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = get_device().device
    log(f"Separating voice from music on {device.upper()}…")
    model = get_model(MODEL)
    model.eval().to(device)
    try:
        audio, sr = sf.read(prepared.music_wav, dtype="float32", always_2d=True)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        wav = torch.from_numpy(audio[:, :2].T.copy())
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        with torch.no_grad():
            out = apply_model(model, ((wav - mean) / std)[None], device=device, split=True,
                              overlap=0.25, progress=False)[0]
        out = out * std + mean
        vocals = out[model.sources.index("vocals")]
        rest = out.sum(0) - vocals
    finally:
        del model
        free_gpu_memory()

    voice = vocals.T.numpy()
    _write(paths["voice"], voice, sr)
    _write(paths["music"], rest.T.numpy(), sr)
    # 16 kHz mono voice for the speech models
    import librosa

    v16 = librosa.resample(voice.mean(axis=1), orig_sr=MUSIC_SR, target_sr=SPEECH_SR, res_type="soxr_hq")
    _write(paths["voice_16k"], v16.astype(np.float32), SPEECH_SR)
    return paths


def _write(path: Path, data: np.ndarray, sr: int) -> None:
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, data, sr, subtype="FLOAT")
    tmp.replace(path)
