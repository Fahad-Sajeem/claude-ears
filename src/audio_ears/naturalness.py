"""How natural does the voice sound? (UTMOS)

UTMOS (SaruLab, University of Tokyo; winner of the VoiceMOS Challenge 2022) predicts the
1–5 rating listeners would give a voice for naturalness. We use the TorchScript export
at https://huggingface.co/balacoon/utmos (MIT license; 413 MB, downloaded on first use).
It was trained on synthetic and natural English speech; noise, music or a phone-quality
recording also pull the score down, so read it together with the noise check.
"""

from __future__ import annotations

import os

import numpy as np

from .device import free_gpu_memory, get_device
from .media import SPEECH_SR

REPO = os.environ.get("AUDIO_EARS_UTMOS_REPO", "balacoon/utmos")
FILENAME = "utmos.jit"
CHUNK_MIN, CHUNK_MAX = 3.0, 10.0  # seconds of speech per scored piece


def chunks(regions: list[dict], min_len: float = CHUNK_MIN, max_len: float = CHUNK_MAX) -> list[tuple[float, float]]:
    """Group speech regions into pieces of about 3–10 s; long ones are cut into equal parts."""
    groups: list[list[float]] = []
    for r in regions:
        if groups and (groups[-1][1] - groups[-1][0] < min_len) and r["end"] - groups[-1][0] <= max_len:
            groups[-1][1] = r["end"]
        else:
            groups.append([r["start"], r["end"]])
    if len(groups) >= 2 and groups[-1][1] - groups[-1][0] < min_len:
        last = groups.pop()
        groups[-1][1] = last[1]  # fold a short last piece into the one before
    out = []
    for a, b in groups:
        n = max(1, int(np.ceil((b - a) / max_len)))
        step = (b - a) / n
        out += [(round(a + k * step, 2), round(a + (k + 1) * step, 2)) for k in range(n)]
    return [(a, b) for a, b in out if b - a >= 1.0]


class Utmos:
    def __init__(self, log=print):
        import torch
        from huggingface_hub import hf_hub_download

        self.torch = torch
        log("Loading the naturalness model (UTMOS)…")
        path = hf_hub_download(repo_id=REPO, filename=FILENAME)
        self.device = "cuda" if get_device().device == "cuda" else "cpu"
        self.model = torch.jit.load(path, map_location=self.device).eval()

    def score(self, clip: np.ndarray) -> float:
        x = np.clip(clip, -1, 1)
        x = self.torch.from_numpy((x * 32767).astype(np.int16)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            return float(self.model(x).item())

    def close(self) -> None:
        del self.model
        free_gpu_memory()


def rate(audio: np.ndarray, regions: list[dict], log=print) -> dict:
    """Naturalness (1–5) for each piece of speech and overall (weighted by length)."""
    pieces = chunks(regions)
    if not pieces:
        return {"mos": None, "chunks": [], "model": "UTMOS22 strong"}
    model = Utmos(log=log)
    try:
        log(f"Rating naturalness of {len(pieces)} pieces…")
        scored = []
        for a, b in pieces:
            mos = model.score(audio[int(a * SPEECH_SR):int(b * SPEECH_SR)])
            scored.append({"start": a, "end": b, "mos": round(mos, 2)})
    finally:
        model.close()
    w = [c["end"] - c["start"] for c in scored]
    return {"mos": round(float(np.average([c["mos"] for c in scored], weights=w)), 2), "chunks": scored,
            "model": "UTMOS22 strong"}
