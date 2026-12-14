"""What else can be heard? Sound events and music regions (PANNs CNN14, 527 AudioSet sounds).

The audio is scanned in 2-second windows every 0.5 s. Each window gets a probability
for every sound; windows where a sound stands out are merged into events with a
start, end and peak confidence.
"""

from __future__ import annotations

import csv
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

from .cnn14 import CHECKPOINT_NAME, CHECKPOINT_URL, LABELS_URL, SAMPLE_RATE, Cnn14
from .device import free_gpu_memory, get_device

WINDOW = 2.0
HOP = 0.5

EVENT_ON = 0.25  # a sound must reach this probability somewhere to count
EVENT_KEEP = 0.12  # …and the event lasts while it stays above this
MUSIC_ON = 0.30
MERGE_GAP = 1.0
MUSIC_MERGE_GAP = 2.0
MIN_MUSIC = 2.0

# Labels that are part of speech itself or too generic to be useful as events
IGNORE = {
    "Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
    "Conversation", "Narration, monologue", "Babbling", "Speech synthesizer", "Silence",
    "Inside, small room", "Inside, large room or hall", "Inside, public space",
    "Outside, urban or manmade", "Outside, rural or natural", "Hubbub, speech noise, speech babble",
    "Sound effect", "Environmental noise", "Static", "Noise", "Hum", "Echo", "Reverberation",
    "Hands", "Music", "Musical instrument",
}
MOODS = ["Happy music", "Funny music", "Sad music", "Tender music", "Exciting music",
         "Angry music", "Scary music"]
INSTRUMENT_GROUPS = {"Plucked string instrument", "Keyboard (musical)", "Percussion",
                     "Mallet percussion", "Brass instrument", "Bowed string instrument",
                     "Wind instrument, woodwind instrument"}


def _models_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "panns"


def _download(url: str, target: Path, log) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading {target.name}…")
    tmp = target.with_suffix(target.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(target)


@lru_cache(maxsize=1)
def labels() -> list[str]:
    path = _models_dir() / "class_labels_indices.csv"
    if not path.exists():
        _download(LABELS_URL, path, print)
    with path.open(encoding="utf-8") as f:
        return [row[2] for row in list(csv.reader(f))[1:]]


@lru_cache(maxsize=1)
def categories() -> dict[str, str]:
    """label → 'human' | 'music_style' | 'mood' | 'instrument' | 'sound' | 'ignore'."""
    names = labels()
    i_music = names.index("Music")
    i_last_music = names.index("Scary music")
    i_first_inst = names.index("Plucked string instrument")
    i_last_inst = names.index("Singing bowl")
    i_human_end = names.index("Children playing")
    cat = {}
    for i, n in enumerate(names):
        if n in IGNORE:
            cat[n] = "ignore"
        elif n in MOODS:
            cat[n] = "mood"
        elif i_first_inst <= i <= i_last_inst:
            cat[n] = "ignore" if n in INSTRUMENT_GROUPS else "instrument"
        elif i_music <= i <= i_last_music:
            cat[n] = "music_style"
        elif i <= i_human_end:
            cat[n] = "human"
        else:
            cat[n] = "sound"
    return cat


class Tagger:
    def __init__(self, log=print):
        import torch

        ckpt = _models_dir() / CHECKPOINT_NAME
        if not ckpt.exists() or ckpt.stat().st_size < 3e8:
            _download(CHECKPOINT_URL, ckpt, log)
        self.device = get_device().device
        log(f"Loading sound recognizer on {self.device.upper()}…")
        self.model = Cnn14(len(labels()))
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
        self.model.load_state_dict(state, strict=False)
        self.model.eval().to(self.device)

    def scan(self, audio32k: np.ndarray, batch: int = 32) -> np.ndarray:
        """(windows, 527) probabilities for 2 s windows every 0.5 s."""
        import torch

        win, hop = int(WINDOW * SAMPLE_RATE), int(HOP * SAMPLE_RATE)
        n = max(1, int(np.ceil((len(audio32k) - win) / hop)) + 1)
        padded = np.pad(audio32k, (0, max(0, (n - 1) * hop + win - len(audio32k))))
        out = []
        with torch.no_grad():
            for b in range(0, n, batch):
                chunk = np.stack([padded[i * hop:i * hop + win] for i in range(b, min(n, b + batch))])
                out.append(self.model(torch.from_numpy(chunk).to(self.device)).cpu().numpy())
        return np.concatenate(out)

    def close(self) -> None:
        del self.model
        free_gpu_memory()


def window_times(n: int) -> np.ndarray:
    return np.arange(n) * HOP + WINDOW / 2  # centre of each window


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges where mask is True."""
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _span(a: int, b: int, duration: float) -> tuple[float, float]:
    start = max(0.0, a * HOP + WINDOW / 2 - HOP / 2)
    end = min(duration, (b - 1) * HOP + WINDOW / 2 + HOP / 2)
    return round(start, 2), round(end, 2)


def find_events(probs: np.ndarray, duration: float) -> list[dict]:
    """Human sounds and other sounds (laughter, applause, door, whoosh…) as time spans."""
    names, cat = labels(), categories()
    events = []
    for j, name in enumerate(names):
        kind = cat[name]
        if kind not in ("human", "sound"):
            continue
        col = probs[:, j]
        if col.max() < EVENT_ON:
            continue
        for a, b in _runs(col >= EVENT_KEEP):
            peak = float(col[a:b].max())
            if peak < EVENT_ON:
                continue
            s, e = _span(a, b, duration)
            events.append({"sound": name, "kind": kind, "start": s, "end": e,
                           "confidence": round(peak, 2)})
    # merge repeats of the same sound that are close together
    events.sort(key=lambda e: (e["sound"], e["start"]))
    merged: list[dict] = []
    for ev in events:
        last = merged[-1] if merged else None
        if last and last["sound"] == ev["sound"] and ev["start"] - last["end"] <= MERGE_GAP:
            last["end"] = max(last["end"], ev["end"])
            last["confidence"] = max(last["confidence"], ev["confidence"])
        else:
            merged.append(dict(ev))
    return sorted(merged, key=lambda e: (e["start"], -e["confidence"]))


def music_regions(probs: np.ndarray, duration: float) -> list[dict]:
    """Where music plays (merged, at least 2 s long)."""
    j = labels().index("Music")
    regions: list[list[float]] = []
    for a, b in _runs(probs[:, j] >= MUSIC_ON):
        s, e = _span(a, b, duration)
        if regions and s - regions[-1][1] <= MUSIC_MERGE_GAP:
            regions[-1][1] = e
        else:
            regions.append([s, e])
    return [{"start": s, "end": e} for s, e in regions if e - s >= MIN_MUSIC]


def region_tags(probs: np.ndarray, start: float, end: float, top: int = 3) -> dict:
    """Average tags inside a time span: moods, styles and instruments."""
    t = window_times(len(probs))
    sel = probs[(t >= start) & (t <= end)]
    if len(sel) == 0:
        return {"moods": [], "styles": [], "instruments": []}
    mean = sel.mean(axis=0)
    names, cat = labels(), categories()

    def best(kind: str, floor: float) -> list[dict]:
        idx = [i for i, n in enumerate(names) if cat[n] == kind and mean[i] >= floor]
        idx.sort(key=lambda i: -mean[i])
        return [{"tag": names[i].replace(" music", "").replace(" (musical)", ""),
                 "score": round(float(mean[i]), 2)} for i in idx[:top]]

    return {"moods": best("mood", 0.05), "styles": best("music_style", 0.08),
            "instruments": best("instrument", 0.08)}


def speech_music_overlap(speech_regions: list[dict], music: list[dict]) -> float:
    """Fraction of speech time that has music under it."""
    speech = sum(r["end"] - r["start"] for r in speech_regions)
    if speech <= 0:
        return 0.0
    overlap = 0.0
    for r in speech_regions:
        for m in music:
            overlap += max(0.0, min(r["end"], m["end"]) - max(r["start"], m["start"]))
    return round(overlap / speech, 3)
