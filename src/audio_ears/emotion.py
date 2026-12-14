"""How does each sentence sound emotionally? (emotion2vec+)

Model: emotion2vec+ large (Alibaba DAMO / FunASR, https://github.com/ddlBoJack/emotion2vec),
used under the FunASR Model License (free use with attribution). It listens to the
sound of the voice only, not the words, and scores 7 emotions.

Each sentence is scored separately. Very short ones (< 1 s) are scored with a bit of
surrounding audio and marked low-confidence; long ones (> 12 s) are scored in ~5 s
windows so a change of emotion inside the sentence is visible.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

import numpy as np

from .device import free_gpu_memory, get_device
from .media import SPEECH_SR

MODEL = os.environ.get("AUDIO_EARS_EMOTION_MODEL", "emotion2vec/emotion2vec_plus_large")
EMOTIONS = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
SHORT = 1.0  # seconds: below this, add context and mark low confidence
LONG = 12.0  # seconds: above this, also score in windows
WINDOW = 5.0


@dataclass
class EmotionResult:
    label: str  # top emotion, or "unclear"
    score: float  # its probability
    probs: dict[str, float]  # all 7 emotions, summing to ~1
    reliable: bool = True  # False for very short sentences
    windows: list[dict] = field(default_factory=list)  # for long sentences: [{start, end, label, score}]

    def to_dict(self) -> dict:
        return asdict(self)


def _english(label: str) -> str:
    return label.split("/")[-1].strip().lower()


class EmotionModel:
    """Load once, score many clips, then close() to free the GPU."""

    def __init__(self, log=print):
        from funasr import AutoModel

        device = get_device().device
        self.device = "cuda:0" if device == "cuda" else "cpu"
        log(f"Loading emotion model on {device.upper()}…")
        self.model = AutoModel(model=MODEL, hub="hf", device=self.device, disable_update=True,
                               disable_pbar=True, log_level="ERROR")

    def probs(self, clip: np.ndarray) -> dict[str, float]:
        res = self.model.generate(np.ascontiguousarray(clip, dtype=np.float32),
                                  granularity="utterance", extract_embedding=False)[0]
        raw = {_english(l): float(s) for l, s in zip(res["labels"], res["scores"])}
        known = {e: raw.get(e, 0.0) for e in EMOTIONS}
        total = sum(known.values())
        # "other" / "<unk>" mass means the model isn't sure; keep 7 emotions, normalized
        return {e: round(v / total, 3) for e, v in known.items()} if total > 0.05 else \
            {e: 0.0 for e in EMOTIONS}

    def close(self) -> None:
        del self.model
        free_gpu_memory()


def _top(probs: dict[str, float]) -> tuple[str, float]:
    if not any(probs.values()):
        return "unclear", 0.0
    label = max(probs, key=probs.get)
    return label, probs[label]


def score_sentences(sentences: list[dict], audio: np.ndarray, log=print) -> list[EmotionResult]:
    """One EmotionResult per sentence (sentences are dicts with start/end)."""
    if not sentences:
        return []
    model = EmotionModel(log=log)
    try:
        log(f"Scoring emotion for {len(sentences)} sentences…")
        out = []
        n = len(audio)
        for s in sentences:
            start, end = s["start"], s["end"]
            dur = end - start
            reliable = dur >= SHORT
            if not reliable:  # pad short clips with surrounding audio
                extra = (SHORT - dur) / 2
                start, end = max(0.0, start - extra), min(n / SPEECH_SR, end + extra)
            clip = audio[int(start * SPEECH_SR):int(end * SPEECH_SR)]
            probs = model.probs(clip)
            windows = []
            if dur > LONG:
                for w0 in np.arange(s["start"], s["end"], WINDOW):
                    w1 = min(w0 + WINDOW, s["end"])
                    if w1 - w0 < 1.5:
                        continue
                    wl, ws = _top(model.probs(audio[int(w0 * SPEECH_SR):int(w1 * SPEECH_SR)]))
                    windows.append({"start": round(float(w0), 2), "end": round(float(w1), 2),
                                    "label": wl, "score": round(ws, 3)})
            label, score = _top(probs)
            out.append(EmotionResult(label, round(score, 3), probs, reliable, windows))
        return out
    finally:
        model.close()


# How "activated" and how pleasant each emotion typically sounds (0..1), used to
# estimate energy and positivity from the emotion probabilities.
AROUSAL = {"angry": 0.9, "fearful": 0.8, "surprised": 0.8, "happy": 0.7,
           "disgusted": 0.5, "neutral": 0.35, "sad": 0.2}
VALENCE = {"happy": 0.9, "surprised": 0.6, "neutral": 0.5, "sad": 0.15,
           "fearful": 0.15, "angry": 0.1, "disgusted": 0.1}


def expected(probs: dict[str, float], table: dict[str, float]) -> float | None:
    total = sum(probs.values())
    if total <= 0:
        return None
    return round(sum(table[e] * p for e, p in probs.items()) / total, 3)
