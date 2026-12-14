"""Who is speaking? Voice fingerprints (SpeechBrain ECAPA) + clustering.

Each sentence gets a voice embedding; sentences whose voices are similar are grouped
into the same speaker. The number of speakers is found automatically unless given.
"""

from __future__ import annotations

import string
from pathlib import Path

import numpy as np

from .device import free_gpu_memory, get_device
from .media import SPEECH_SR
from .transcribe import Sentence

MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MIN_EMBED_SECONDS = 0.8  # shorter sentences are too short for a reliable fingerprint
WINDOW = 3.0  # long sentences are embedded in 3 s windows and averaged
# Cosine distance (average over two groups of sentences) below which they count as the
# same person. Single sentences of one person reach 0.75 apart; different people are
# mostly 0.75–1.0. 0.62 split one person into two in 6 of 10 test conversations.
SAME_SPEAKER_DISTANCE = 0.70


def _models_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models"


def _load_encoder(device: str):
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    return EncoderClassifier.from_hparams(
        source=MODEL_SOURCE,
        savedir=str(_models_dir() / "spkrec-ecapa-voxceleb"),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,  # Windows can't always create symlinks
    )


def _embed(encoder, audio: np.ndarray, device: str) -> np.ndarray:
    import torch

    win = int(WINDOW * SPEECH_SR)
    chunks = [audio[i:i + win] for i in range(0, len(audio), win)]
    # fold a short tail into the previous window
    if len(chunks) > 1 and len(chunks[-1]) < MIN_EMBED_SECONDS * SPEECH_SR:
        tail = chunks.pop()
        chunks[-1] = np.concatenate([chunks[-1], tail])
    vecs = []
    with torch.no_grad():
        for c in chunks:
            t = torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32)).unsqueeze(0).to(device)
            vecs.append(encoder.encode_batch(t).squeeze().cpu().numpy())
    v = np.mean(vecs, axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def label_name(i: int) -> str:
    letters = string.ascii_uppercase
    return letters[i] if i < 26 else f"{letters[i // 26 - 1]}{letters[i % 26]}"


def cluster(embeddings: np.ndarray, num_speakers: int | None = None) -> np.ndarray:
    """Group embeddings by voice. Returns a cluster id per row."""
    n = len(embeddings)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1 or num_speakers == 1:
        return np.zeros(n, dtype=int)
    from sklearn.cluster import AgglomerativeClustering

    if num_speakers:
        algo = AgglomerativeClustering(n_clusters=min(num_speakers, n), metric="cosine", linkage="average")
    else:
        algo = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                       distance_threshold=SAME_SPEAKER_DISTANCE)
    return algo.fit_predict(embeddings)


def assign_speakers(
    sentences: list[Sentence],
    audio: np.ndarray,
    num_speakers: int | None = None,
    log=print,
) -> list[Sentence]:
    """Set `speaker` ("A", "B", …) on every sentence, in order of first appearance."""
    if not sentences:
        return sentences
    device = get_device().device
    log(f"Identifying speakers on {device.upper()}…")
    if device == "cuda":
        device = "cuda:0"  # SpeechBrain expects an explicit GPU index
    encoder = _load_encoder(device)
    try:
        long_idx, vecs = [], []
        for i, s in enumerate(sentences):
            if s.duration >= MIN_EMBED_SECONDS:
                seg = audio[int(s.start * SPEECH_SR):int(s.end * SPEECH_SR)]
                vecs.append(_embed(encoder, seg, device))
                long_idx.append(i)
    finally:
        del encoder
        free_gpu_memory()

    if not long_idx:  # only very short utterances: can't tell voices apart
        for s in sentences:
            s.speaker = "A"
        return sentences

    emb = np.stack(vecs)
    ids = cluster(emb, num_speakers)

    # Name clusters A, B, C… in order of who speaks first.
    order: dict[int, str] = {}
    for c in ids:
        order.setdefault(int(c), label_name(len(order)))
    for i, c in zip(long_idx, ids):
        sentences[i].speaker = order[int(c)]

    # Short sentences: give them the voice of the nearest cluster centre, or the
    # neighbouring sentence when they're too short to embed at all.
    for i, s in enumerate(sentences):
        if s.speaker is None:
            nearest = min(long_idx, key=lambda j: abs(sentences[j].start - s.start))
            s.speaker = sentences[nearest].speaker
    return sentences


def speaker_stats(sentences: list[Sentence]) -> list[dict]:
    """Talk time and share per speaker."""
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for s in sentences:
        totals[s.speaker] = totals.get(s.speaker, 0.0) + s.duration
        counts[s.speaker] = counts.get(s.speaker, 0) + 1
    all_time = sum(totals.values()) or 1.0
    return [
        {"speaker": spk, "talk_time": round(t, 1), "share": round(100 * t / all_time),
         "sentences": counts[spk]}
        for spk, t in sorted(totals.items(), key=lambda kv: -kv[1])
    ]
