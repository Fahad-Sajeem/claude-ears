"""Speech to text with word timestamps (faster-whisper).

Default model: large-v3-turbo. If it can't load or runs out of GPU memory, the next
model in the chain is tried: large-v3-turbo → medium → small. On the CPU the chain
starts at small, because the larger models are very slow there.

Choose a model yourself with AUDIO_EARS_WHISPER_MODEL (tiny, base, small, medium,
large-v3-turbo, large-v3, ...).
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import asdict, dataclass, field

import numpy as np

from .device import free_gpu_memory, get_device
from .media import SPEECH_SR

GPU_CHAIN = ["large-v3-turbo", "medium", "small"]
CPU_CHAIN = ["small", "base"]

SENTENCE_END = re.compile(r"[.!?…。！？]['\")\]]*$")
SENTENCE_GAP = 1.0  # seconds of silence that also ends a sentence
MAX_SENTENCE = 30.0  # split runaway sentences without punctuation


@dataclass
class Word:
    word: str
    start: float
    end: float
    probability: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Sentence:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "speaker": self.speaker,
                "text": self.text, "words": [w.to_dict() for w in self.words]}


@dataclass
class TranscriptResult:
    language: str
    language_probability: float
    model: str
    words: list[Word]
    sentences: list[Sentence]

    def to_dict(self) -> dict:
        return {"language": self.language, "language_probability": self.language_probability,
                "model": self.model, "sentences": [s.to_dict() for s in self.sentences]}


def _enable_cuda_dlls() -> None:
    """On Windows, CTranslate2 needs cuBLAS/cuDNN DLLs. PyTorch already ships them,
    so point the DLL search at torch/lib instead of requiring a CUDA install."""
    if sys.platform != "win32":
        return
    try:
        import torch

        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(lib):
            os.add_dll_directory(lib)
            if lib not in os.environ.get("PATH", ""):
                os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def _model_chain() -> tuple[list[str], str]:
    device = get_device().device
    chosen = os.environ.get("AUDIO_EARS_WHISPER_MODEL", "").strip()
    chain = GPU_CHAIN if device == "cuda" else CPU_CHAIN
    if chosen:
        chain = [chosen] + [m for m in chain if m != chosen]
    return chain, device


def _is_memory_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(k in text for k in ("out of memory", "cudnn", "cublas", "cuda failed", "insufficient"))


CLIP_GAP = 1.0  # speech regions closer than this are transcribed together (keeps context)
CLIP_MAX = 25.0  # Whisper works on 30 s windows
CLIP_PAD = 0.2


def group_regions(regions, duration: float) -> list[float]:
    """Speech regions → clip_timestamps [start1, end1, start2, end2, ...].

    Whisper's own VAD filter glues all speech together with the silences cut out,
    and then it can skip a sentence that repeats the one before it. Giving Whisper
    our own regions as separate clips avoids that, and still keeps it away from
    long silences and music where it might invent words.
    """
    groups: list[list[float]] = []
    for r in regions:
        if groups and r.start - groups[-1][1] < CLIP_GAP and r.end - groups[-1][0] <= CLIP_MAX:
            groups[-1][1] = r.end
        else:
            groups.append([r.start, r.end])
    flat: list[float] = []
    for s, e in groups:
        flat += [round(max(0.0, s - CLIP_PAD), 3), round(min(duration, e + CLIP_PAD), 3)]
    return flat


def missed_speech(regions, words: list[Word], min_len: float = 0.6) -> list[dict]:
    """Speech regions where Whisper produced no words at all."""
    missed = []
    for r in regions:
        if r.end - r.start < min_len:
            continue
        if not any(w.end > r.start and w.start < r.end for w in words):
            missed.append({"start": r.start, "end": r.end})
    return missed


def transcribe(audio: np.ndarray, language: str | None = None, regions=None, log=print) -> TranscriptResult:
    """Transcribe 16 kHz mono audio. Tries the model chain until one works.

    `regions` (from vad.speech_regions) limits Whisper to where people speak.
    """
    _enable_cuda_dlls()
    from faster_whisper import WhisperModel

    chain, device = _model_chain()
    last_error: Exception | None = None
    for name in chain:
        model = None
        try:
            compute = "int8_float16" if device == "cuda" else "int8"
            log(f"Loading Whisper {name} on {device.upper()}…")
            model = WhisperModel(name, device=device, compute_type=compute)
            where = (dict(clip_timestamps=group_regions(regions, len(audio) / SPEECH_SR))
                     if regions else dict(vad_filter=True, vad_parameters={"min_silence_duration_ms": 300}))
            segments, info = model.transcribe(
                audio,
                language=language,
                word_timestamps=True,
                condition_on_previous_text=False,  # stops repeated-phrase loops
                beam_size=5,
                **where,
            )
            words = [
                Word(w.word.strip(), round(w.start, 3), round(w.end, 3), round(w.probability, 3))
                for seg in segments for w in (seg.words or []) if w.word.strip()
            ]
            return TranscriptResult(
                language=info.language,
                language_probability=round(info.language_probability, 3),
                model=name,
                words=words,
                sentences=split_sentences(words),
            )
        except Exception as exc:  # try the next, smaller model
            last_error = exc
            reason = "not enough GPU memory" if _is_memory_error(exc) else str(exc).splitlines()[0]
            log(f"Whisper {name} failed ({reason}); trying a smaller model.")
        finally:
            del model
            free_gpu_memory()
    raise RuntimeError(f"Transcription failed with every model ({', '.join(chain)}): {last_error}")


def split_sentences(words: list[Word]) -> list[Sentence]:
    """Group words into sentences: end at . ! ? or at a silence ≥ 1 s."""
    sentences: list[Sentence] = []
    current: list[Word] = []

    def flush() -> None:
        if current:
            text = " ".join(w.word for w in current)
            text = re.sub(r"\s+([,.!?;:…%'])", r"\1", text)  # "hello ," → "hello,"
            sentences.append(Sentence(current[0].start, current[-1].end, text, list(current)))
            current.clear()

    for i, w in enumerate(words):
        if current and (w.start - current[-1].end >= SENTENCE_GAP
                        or w.end - current[0].start > MAX_SENTENCE):
            flush()
        current.append(w)
        if SENTENCE_END.search(w.word):
            flush()
    flush()
    return sentences


def _digit_tokens(model) -> list[int]:
    """Whisper tokens that would write a number as digits (or %, $, …)."""
    vocab = model.hf_tokenizer.get_vocab()
    return sorted(i for tok, i in vocab.items() if any(c.isdigit() or c in "%$€£" for c in tok))


def spoken_words(audio: np.ndarray, spans: list[tuple[float, float]], language: str | None = None,
                 log=print) -> list[str]:
    """Re-listen to short moments with digits switched off, so numbers come out as the
    words actually spoken ("two zero two six" vs "twenty twenty-six"). One text per span."""
    if not spans:
        return []
    _enable_cuda_dlls()
    from faster_whisper import WhisperModel

    chain, device = _model_chain()
    last_error: Exception | None = None
    total = len(audio) / SPEECH_SR
    for name in chain:
        model = None
        try:
            compute = "int8_float16" if device == "cuda" else "int8"
            log(f"Loading Whisper {name} to check how numbers and acronyms are read…")
            model = WhisperModel(name, device=device, compute_type=compute)
            suppress = [-1] + _digit_tokens(model)
            out = []
            for start, end in spans:
                pad = max(0.4, (1.5 - (end - start)) / 2)  # at least 1.5 s of audio
                a, b = max(0.0, start - pad), min(total, end + pad)
                clip = audio[int(a * SPEECH_SR):int(b * SPEECH_SR)]
                segments, _ = model.transcribe(clip, language=language, beam_size=5,
                                               suppress_tokens=suppress, without_timestamps=True,
                                               condition_on_previous_text=False, vad_filter=False)
                out.append(" ".join(seg.text.strip() for seg in segments).strip())
            return out
        except Exception as exc:
            last_error = exc
            reason = "not enough GPU memory" if _is_memory_error(exc) else str(exc).splitlines()[0]
            log(f"Whisper {name} failed ({reason}); trying a smaller model.")
        finally:
            del model
            free_gpu_memory()
    raise RuntimeError(f"Re-listening failed with every model ({', '.join(chain)}): {last_error}")
