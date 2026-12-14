"""Pronunciation: were the words said with the right sounds?

A phoneme recognizer (wav2vec2 fine-tuned to write speech as IPA sounds, not words:
facebook/wav2vec2-lv-60-espeak-cv-ft, Apache-2.0, ~1.2 GB) writes down the sounds it hears
in each sentence. The expected sounds come from the CMU Pronouncing Dictionary (American
English, BSD license, ~3.5 MB, downloaded on first use). The two are lined up sentence by
sentence and every word gets a score and a list of wrong, missing or extra sounds.

The reference is American English. Accent differences (cot/caught, flapped t, reduced
vowels, "r" colouring) are accepted, so an accent is not an error. Words that are not in
the dictionary (most names and brands) are listed as "not checked" rather than guessed.

Kept separate from the model on purpose: decoding (needs the GPU, cached) gives a plain
list of sounds with times, and everything after that is pure Python (fast tests).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .device import free_gpu_memory, get_device
from .media import SPEECH_SR

MODEL_REPO = os.environ.get("AUDIO_EARS_PHONEME_REPO", "facebook/wav2vec2-lv-60-espeak-cv-ft")
# The main branch only has a pickled .bin file; this is Hugging Face's safetensors
# conversion of the same weights (pull request #4), pinned by commit.
MODEL_REVISION = os.environ.get("AUDIO_EARS_PHONEME_REVISION", "0c380a877907192512147c466ead03055f200cad")
CMUDICT_COMMIT = "0f8072f814306c5ee4fbf992ed853601b12c01f9"
CMUDICT_URL = f"https://raw.githubusercontent.com/cmusphinx/cmudict/{CMUDICT_COMMIT}/cmudict.dict"
FRAME = 0.02  # seconds per model output frame
CLIP_PAD = 0.3
CLIP_MAX = 30.0

# --------------------------------------------------------------------------- sound units
# A small English set (ARPAbet without stress, written in IPA) that both sides fold into.

VOWELS = {"ɑ", "æ", "ʌ", "ə", "ɔ", "aʊ", "aɪ", "ɛ", "ɝ", "eɪ", "ɪ", "i", "oʊ", "ɔɪ", "ʊ", "u"}
CONSONANTS = {"b", "tʃ", "d", "ð", "f", "ɡ", "h", "dʒ", "k", "l", "m", "n", "ŋ", "p", "ɹ", "s",
              "ʃ", "t", "θ", "v", "w", "j", "z", "ʒ"}
FLAP = "ɾ"
UNKNOWN = "?"  # a sound outside English
UNITS = VOWELS | CONSONANTS | {FLAP, UNKNOWN}

CMU = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɝ",
       "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
       "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "dʒ",
       "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s",
       "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}

# The model writes espeak-style IPA, including some joined symbols; split them into units.
TOKEN_UNITS = {
    "ɐ": ["ə"], "ᵻ": ["ɪ"], "iː": ["i"], "uː": ["u"], "ɑː": ["ɑ"], "ɔː": ["ɔ"], "ɒ": ["ɑ"],
    "aː": ["ɑ"], "ɜː": ["ɝ"], "ɜ": ["ɝ"], "ɚ": ["ɝ"], "əː": ["ɝ"], "ɪɹ": ["ɪ", "ɹ"],
    "ɛɹ": ["ɛ", "ɹ"], "ɑːɹ": ["ɑ", "ɹ"], "ɔːɹ": ["ɔ", "ɹ"], "oːɹ": ["ɔ", "ɹ"], "ʊɹ": ["ʊ", "ɹ"],
    "əl": ["ə", "l"], "l̩": ["ə", "l"], "n̩": ["ə", "n"], "aɪɚ": ["aɪ", "ɝ"], "aɪə": ["aɪ", "ə"],
    "o": ["oʊ"], "oː": ["oʊ"], "əʊ": ["oʊ"], "e": ["eɪ"], "eː": ["eɪ"], "ɛː": ["ɛ"], "ɪː": ["ɪ"],
    "æː": ["æ"], "ʊː": ["ʊ"], "a": ["æ"], "ɑ": ["ɑ"], "ɔ": ["ɔ"], "r": ["ɹ"], "ʁ": ["ɹ"], "ɻ": ["ɹ"],
    "ɫ": ["l"], "ʔ": ["t"], "g": ["ɡ"], "ts": ["t", "s"], "ju": ["j", "u"], "iə": ["i", "ə"],
    "eə": ["ɛ", "ə"], "ɾ": [FLAP], "tʰ": ["t"], "kʰ": ["k"], "pʰ": ["p"],
}

# Short words that are said quickly in running speech: aligned, never reported.
FUNCTION_WORDS = set("""a an the and or but of to in on at by for from with as is am are was were be been
it its it's i i'm me my we us our you your he him his she her they them their this that these those
there here than then so if not no do does did have has had will would can could shall should may
might must just very up out off over into onto about what who whom which when where why how all
any some each one oh uh um""".split())


def cmu_units(phones: list[str]) -> list[tuple[str, int | None]]:
    """CMU phones ("K", "AH1", …) → [(unit, stress)]; unstressed "AH" becomes schwa."""
    out = []
    for p in phones:
        base, stress = (p[:-1], int(p[-1])) if p[-1].isdigit() else (p, None)
        unit = CMU[base]
        if base == "AH" and stress == 0:
            unit = "ə"
        out.append((unit, stress))
    return canonical(out)


def token_units(token: str) -> list[str]:
    if token in TOKEN_UNITS:
        return TOKEN_UNITS[token]
    if token in UNITS:
        return [token]
    if token.rstrip("ː") in UNITS:
        return [token.rstrip("ː")]
    return [UNKNOWN]


def canonical(seq: list) -> list:
    """Same spelling for both sides: a central vowel + r that closes a syllable becomes one
    "ɝ" ("butter", "her"), but not when the r starts the next syllable ("arrive").
    Items are (unit, stress, …) tuples (expected) or {"p": unit, …} dicts (heard)."""
    def unit(x):
        return x["p"] if isinstance(x, dict) else x[0]

    out: list = []
    for k, item in enumerate(seq):
        nxt = unit(seq[k + 1]) if k + 1 < len(seq) else None
        if unit(item) == "ɹ" and out and unit(out[-1]) in ("ə", "ʌ", "ɝ") and nxt not in VOWELS:
            prev = out[-1]
            out[-1] = dict(prev, p="ɝ") if isinstance(prev, dict) else ("ɝ",) + tuple(prev[1:])
            continue
        out.append(dict(item) if isinstance(item, dict) else tuple(item))
    return out


# --------------------------------------------------------------------------- dictionary


def _models_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "cmudict"


def dictionary(log=print) -> dict[str, list[list[str]]]:
    """word → list of pronunciations (CMU phones). Downloaded once (~3.5 MB)."""
    path = _models_dir() / f"cmudict-{CMUDICT_COMMIT[:8]}.dict"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log("Downloading the CMU pronouncing dictionary…")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(CMUDICT_URL, tmp)
        tmp.replace(path)
    return _load_dictionary(str(path))


@lru_cache(maxsize=1)
def _load_dictionary(path: str) -> dict[str, list[list[str]]]:
    return parse_dictionary(Path(path).read_text(encoding="utf-8", errors="replace"))


def parse_dictionary(text: str) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        head, *phones = line.split()
        word = re.sub(r"\(\d+\)$", "", head)
        if phones:
            out.setdefault(word, []).append(phones)
    return out


def clean_word(word: str) -> str:
    w = word.strip().lower().replace("’", "'")
    return re.sub(r"^[^a-z']+|[^a-z']+$", "", w)


# Everyday forms the dictionary leaves out: "used to" and "supposed to" are said with /st/
EXTRA_FORMS = {"used": [["Y", "UW1", "S", "T"]], "supposed": [["S", "AH0", "P", "OW1", "S", "T"]]}


def pronunciations(word: str, cmu: dict[str, list[list[str]]]) -> list[list[tuple[str, int | None]]]:
    """All dictionary pronunciations of a word as units; [] when it isn't in the dictionary."""
    w = clean_word(word)
    if re.search(r"\d", word) or not w or not re.fullmatch(r"[a-z']+(-[a-z']+)*", w):
        return []
    if w in cmu:
        return [cmu_units(p) for p in cmu[w] + EXTRA_FORMS.get(w, [])]
    if "-" in w:  # "well-known": join the parts (first pronunciation of each)
        parts = [cmu.get(p) for p in w.split("-")]
        if all(parts):
            return [cmu_units([ph for p in parts for ph in p[0]])]
        return []
    for cut in ("'s", "s", "es"):  # possessive or plural of a known word ("vaporizes")
        stem = w[:-len(cut)]
        if w.endswith(cut) and len(stem) >= 2 and stem in cmu:
            base = cmu[stem][0]
            last = re.sub(r"\d", "", base[-1])
            if last in ("S", "Z", "SH", "ZH", "CH", "JH"):
                end = ["IH0", "Z"]
            elif cut == "es":
                continue  # "es" only follows a hissing sound
            else:
                end = ["S"] if last in ("P", "T", "K", "F", "TH") else ["Z"]
            return [cmu_units(base + end)]
    return []


# --------------------------------------------------------------------------- model


class PhonemeModel:
    def __init__(self, log=print):
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from torchaudio.models import wav2vec2_model

        self.torch = torch
        log("Loading the phoneme model (wav2vec2 espeak)…")
        kw = {"revision": MODEL_REVISION}
        cfg = json.loads(Path(hf_hub_download(MODEL_REPO, "config.json", **kw)).read_text(encoding="utf-8"))
        vocab = json.loads(Path(hf_hub_download(MODEL_REPO, "vocab.json", **kw)).read_text(encoding="utf-8"))
        weights = load_file(hf_hub_download(MODEL_REPO, "model.safetensors", **kw))
        # Built with torchaudio's wav2vec2 (same layers as the Hugging Face model), so this
        # does not need a newer transformers/torch than the project already uses.
        model = wav2vec2_model(
            extractor_mode=f"{cfg['feat_extract_norm']}_norm",
            extractor_conv_layer_config=list(zip(cfg["conv_dim"], cfg["conv_kernel"], cfg["conv_stride"])),
            extractor_conv_bias=cfg["conv_bias"], encoder_embed_dim=cfg["hidden_size"],
            encoder_projection_dropout=0.0, encoder_pos_conv_kernel=cfg["num_conv_pos_embeddings"],
            encoder_pos_conv_groups=cfg["num_conv_pos_embedding_groups"],
            encoder_num_layers=cfg["num_hidden_layers"], encoder_num_heads=cfg["num_attention_heads"],
            encoder_attention_dropout=0.0, encoder_ff_interm_features=cfg["intermediate_size"],
            encoder_ff_interm_dropout=0.0, encoder_dropout=0.0,
            encoder_layer_norm_first=cfg["do_stable_layer_norm"], encoder_layer_drop=0.0,
            aux_num_out=cfg["vocab_size"])

        def part(prefix: str) -> dict:
            return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}

        enc = part("wav2vec2.encoder.")
        for k in list(enc):  # newer exports name the weight-norm parts differently
            if k.endswith("parametrizations.weight.original0"):
                enc[k.replace("parametrizations.weight.original0", "weight_g")] = enc.pop(k)
            elif k.endswith("parametrizations.weight.original1"):
                enc[k.replace("parametrizations.weight.original1", "weight_v")] = enc.pop(k)
        model.feature_extractor.load_state_dict(part("wav2vec2.feature_extractor."))
        model.encoder.feature_projection.load_state_dict(part("wav2vec2.feature_projection."))
        model.encoder.transformer.load_state_dict(enc)
        model.aux.load_state_dict(part("lm_head."))
        del weights
        self.device = "cuda" if get_device().device == "cuda" else "cpu"
        self.half = self.device == "cuda"
        model = model.half() if self.half else model
        self.model = model.to(self.device).eval()

        tokens = sorted(vocab, key=vocab.get)
        self.tokens = tokens
        self.blank = vocab.get("<pad>", 0)
        skip = {"<pad>", "<s>", "</s>", "<unk>"}
        self.units = sorted(UNITS)
        index = {u: i for i, u in enumerate(self.units)}
        fold = np.zeros((len(tokens), len(self.units)), dtype=np.float32)
        for i, t in enumerate(tokens):
            if t not in skip:
                fold[i, index[token_units(t)[0]]] = 1.0
        self.fold = fold

    def decode(self, clip: np.ndarray, offset: float) -> list[dict]:
        """Sounds in a clip: [{"p": unit, "t": seconds, "alts": {unit: probability}}]."""
        x = clip.astype(np.float32)
        x = (x - x.mean()) / (x.std() + 1e-7)
        t = self.torch.from_numpy(x)[None].to(self.device)
        with self.torch.no_grad():
            logits = self.model(t.half() if self.half else t)[0][0].float()
            probs = self.torch.softmax(logits, -1).cpu().numpy()
        return runs_to_phones(probs, self.tokens, self.blank, self.fold, self.units, offset)

    def close(self) -> None:
        del self.model
        free_gpu_memory()


def runs_to_phones(probs: np.ndarray, tokens: list[str], blank: int, fold: np.ndarray,
                   units: list[str], offset: float) -> list[dict]:
    """Greedy CTC reading: each run of the same symbol is one sound; its runner-up sounds
    (summed over the model's symbols that mean the same unit) are kept as alternatives."""
    best = probs.argmax(-1)
    folded = probs @ fold
    out = []
    i = 0
    while i < len(best):
        j = i
        while j < len(best) and best[j] == best[i]:
            j += 1
        tok = tokens[best[i]]
        if best[i] != blank and tok not in ("<s>", "</s>", "<unk>"):
            mean = folded[i:j].mean(0)
            top = np.argsort(mean)[::-1][:3]
            alts = {units[k]: round(float(mean[k]), 2) for k in top if mean[k] >= 0.05}
            t = round(offset + (i + j) / 2 * FRAME, 3)
            for n, u in enumerate(token_units(tok)):
                out.append({"p": u, "t": t, "alts": alts if n == 0 else {u: 1.0}})
        i = j
    return out


def spans_for(sentences: list[dict], duration: float) -> list[tuple[float, float]]:
    out = []
    for s in sentences:
        a, b = max(0.0, s["start"] - CLIP_PAD), min(duration, s["end"] + CLIP_PAD)
        n = max(1, int(np.ceil((b - a) / CLIP_MAX)))
        step = (b - a) / n
        out += [(round(a + k * step, 3), round(a + (k + 1) * step, 3)) for k in range(n)]
    return out


def decode_spans(audio: np.ndarray, spans: list[tuple[float, float]], log=print) -> list[dict]:
    """Run the phoneme model over each span (one model load, freed afterwards)."""
    if not spans:
        return []
    model = PhonemeModel(log=log)
    try:
        log(f"Listening for sounds in {len(spans)} sentences…")
        out = []
        for a, b in spans:
            clip = audio[int(a * SPEECH_SR):int(b * SPEECH_SR)]
            phones = model.decode(clip, a) if len(clip) >= SPEECH_SR // 10 else []
            out.append({"start": a, "end": b, "phones": canonical(phones)})
        return out
    finally:
        model.close()


# --------------------------------------------------------------------------- alignment

SUB, INDEL, GAP, EDGE = 1.0, 0.75, 0.4, 0.3  # costs (EDGE + INDEL > SUB): wrong sound, missing/extra, between words, clip edge
UNSURE = 0.4  # the expected sound was the model's runner-up
REDUCED = {"ə", "ɪ", "ʌ"}
WILD = "*"  # a word we can't spell out (name, number): may cover any sounds


def sound_cost(exp: str, stress: int | None, nxt: str | None, heard: dict) -> tuple[float, str]:
    """Cost of hearing `heard` where `exp` was expected, and a label: ok / accent / unsure / wrong."""
    h = heard["p"]
    if h == exp:
        return 0.0, "ok"
    if h == FLAP and exp in ("t", "d"):
        return 0.0, "accent"
    pair = {exp, h}
    if pair == {"ɑ", "ɔ"}:  # cot–caught
        return 0.0, "accent"
    if stress == 0 and exp in VOWELS and h in REDUCED | {exp}:
        return 0.0, "accent"  # unstressed vowels relax towards "uh"/"ih"
    if stress == 0 and pair in ({"i", "ɪ"}, {"u", "ʊ"}, {"ɝ", "ə"}):
        return 0.0, "accent"
    if nxt == "ɹ" and pair in ({"ɛ", "eɪ"}, {"ɔ", "oʊ"}, {"ɪ", "i"}, {"ʊ", "u"}, {"ɑ", "ɔ"}, {"ɛ", "æ"},
                               {"ʊ", "ɝ"}, {"ʊ", "ɔ"}, {"ʊ", "oʊ"}):
        return 0.0, "accent"  # vowels before r vary by accent ("sure", "you're")
    if exp == "ɝ" and h == "ɹ":
        return 0.0, "accent"  # a syllabic r
    if pair in ({"i", "ɪ"}, {"u", "ʊ"}, {"ʌ", "ə"}):
        return 0.4, "unsure"
    if heard["alts"].get(exp, 0) >= 0.2 or heard["alts"].get(h, 1.0) < 0.5:
        return UNSURE, "unsure"  # the model itself wasn't sure what it heard
    return SUB, "wrong"


def drop_cost(e: "Expected", prev: str | None, nxt: str | None) -> tuple[float, str]:
    """Cost of not hearing an expected sound at all."""
    if e.unit == WILD:
        return 0.0, "wild"
    if e.unit == "ɹ" and prev in VOWELS and nxt not in VOWELS:
        return 0.0, "accent"  # r after a vowel is silent in many accents ("air", "share")
    return INDEL, "missing"


@dataclass
class Expected:
    unit: str
    stress: int | None
    word: int  # index into the words list
    last: bool  # last sound of its word


@dataclass
class Alignment:
    cost: float
    pairs: list[tuple[int | None, int | None, str]] = field(default_factory=list)  # (exp, heard, label)


def align(expected: list[Expected], heard: list[dict]) -> Alignment:
    """Global alignment of expected sounds against heard sounds (dynamic programming)."""
    n, m = len(expected), len(heard)
    inf = float("inf")
    d = np.full((n + 1, m + 1), inf)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1 diag, 2 up (missing), 3 left (extra)
    labels: dict[tuple[int, int], str] = {}
    drop_labels: dict[int, str] = {}
    d[0, 0] = 0.0
    for j in range(1, m + 1):
        d[0, j], back[0, j] = d[0, j - 1] + EDGE, 3
    for i in range(1, n + 1):
        e = expected[i - 1]
        wild = e.unit == WILD
        nxt = expected[i].unit if i < n and expected[i].word == e.word else None
        prev = expected[i - 2].unit if i >= 2 and expected[i - 2].word == e.word else None
        dc, drop_labels[i] = drop_cost(e, prev, nxt)
        d[i, 0], back[i, 0] = d[i - 1, 0] + dc, 2
        if i == n:
            ins = EDGE
        elif wild:
            ins = 0.0
        else:
            ins = GAP if e.last else INDEL
        for j in range(1, m + 1):
            best, how = d[i - 1, j] + dc, 2
            if not wild:
                c, lab = sound_cost(e.unit, e.stress, nxt, heard[j - 1])
                if d[i - 1, j - 1] + c < best:
                    best, how = d[i - 1, j - 1] + c, 1
                    labels[(i, j)] = lab
            if d[i, j - 1] + ins < best:
                best, how = d[i, j - 1] + ins, 3
            d[i, j], back[i, j] = best, how
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        how = back[i, j]
        if how == 1:
            pairs.append((i - 1, j - 1, labels[(i, j)]))
            i, j = i - 1, j - 1
        elif how == 2:
            pairs.append((i - 1, None, drop_labels[i]))
            i -= 1
        else:
            pairs.append((i - 1 if i > 0 else None, j - 1, "extra"))
            j -= 1
    pairs.reverse()
    return Alignment(float(d[n, m]), pairs)


# --------------------------------------------------------------------------- scoring


def checkable_words(a: dict, pairs=None) -> list[dict]:
    """Every heard word in order, marked `check` when its sounds should be scored.
    With a script only words that matched it exactly are scored (numbers and acronyms
    have their own reading check); without one, clear dictionary words are scored."""
    words = [w for s in a["sentences"] for w in s["words"]]
    equal: set[tuple] = set()
    other: set[tuple] = set()
    if pairs is not None:
        for st, hts in pairs:
            ok = len(hts) == 1 and st.norm == hts[0].norm and st.kind == "word"
            for h in hts:
                (equal if ok else other).add((h.start, h.end))
    out = []
    for w in words:
        key = (w.get("start"), w.get("end"))
        text = clean_word(w["word"])
        acronym = w["word"].strip(" .,!?;:\"'").isupper() and len(text) <= 5
        if pairs is not None:
            check = key in equal and key not in other
        else:
            check = (w.get("probability") or 0) >= 0.5
        digits = bool(re.search(r"\d", w["word"]))
        check = check and bool(text) and not acronym and not digits and text not in FUNCTION_WORDS
        out.append({"word": w["word"].strip(), "start": w.get("start"), "end": w.get("end"), "check": check})
    return out


def _sentence_expected(words: list[dict], cmu, choice: dict[int, int]) -> list[Expected]:
    exp: list[Expected] = []
    for k, w in enumerate(words):
        prons = w["prons"]
        if not prons:
            exp.append(Expected(WILD, None, k, True))
            continue
        units = prons[choice.get(k, 0)]
        for n, (u, s) in enumerate(units):
            exp.append(Expected(u, s, k, n == len(units) - 1))
    return exp


def _choose_variants(sent: list[dict], heard: list[dict], cmu) -> dict[int, int]:
    """For words with several dictionary pronunciations, pick the one closest to the
    sounds heard where the word sits (a quick local alignment, not the whole sentence)."""
    multi = [k for k, w in enumerate(sent) if len(w["prons"]) > 1]
    if not multi:
        return {}
    exp = _sentence_expected(sent, cmu, {})
    first = align(exp, heard)
    where: dict[int, list[int]] = {}
    for e_i, h_j, _ in first.pairs:
        if e_i is not None and h_j is not None:
            where.setdefault(exp[e_i].word, []).append(h_j)
    choice = {}
    for k in multi:
        near = where.get(k) or where.get(k - 1, [])[-1:] + where.get(k + 1, [])[:1]
        if not near:
            continue
        lo, hi = max(0, min(near) - 2), min(len(heard), max(near) + 3)
        costs = []
        for v, units in enumerate(sent[k]["prons"]):
            local = [Expected(u, st, 0, n == len(units) - 1) for n, (u, st) in enumerate(units)]
            costs.append(align(local, heard[lo:hi]).cost)
        choice[k] = int(np.argmin(costs))
    return choice


def score_words(words: list[dict], decoded: list[dict], cmu) -> list[dict]:
    """Score each checkable word against the sounds heard in its sentence.

    words: from checkable_words; decoded: from decode_spans; cmu: the dictionary."""
    results: list[dict] = []
    groups: list[list[int]] = [[] for _ in decoded]
    for k, w in enumerate(words):
        if w["start"] is None:
            continue
        mid = (w["start"] + w["end"]) / 2
        for g, span in enumerate(decoded):
            if span["start"] <= mid <= span["end"]:
                groups[g].append(k)
                break
    for g, idx in enumerate(groups):
        if not idx:
            continue
        sent = [dict(words[k], prons=pronunciations(words[k]["word"], cmu)) for k in idx]
        heard = decoded[g]["phones"]
        choice = _choose_variants(sent, heard, cmu)
        exp = _sentence_expected(sent, cmu, choice)
        best = align(exp, heard)
        per: dict[int, list] = {k: [] for k in range(len(sent))}
        for e_i, h_j, lab in best.pairs:
            if e_i is None:
                continue
            e = exp[e_i]
            if lab == "extra" and (e.last or e.unit == WILD):
                continue  # between words: breath, linking sounds
            per[e.word].append((e, heard[h_j] if h_j is not None else None, lab))
        for k, w in enumerate(sent):
            if not w["check"]:
                continue
            if not w["prons"]:
                results.append({"word": w["word"].strip(".,!?;:\"'"), "start": w["start"], "end": w["end"],
                                "checked": False})
                continue
            results.append(_word_result(w, per[k]))
    return results


def _word_result(w: dict, items: list) -> dict:
    expected = [e.unit for e, h, lab in items if lab != "extra"]
    heard = [h["p"] for e, h, lab in items if h is not None]
    cost, problems = 0.0, []
    counts = {"wrong": 0, "missing": 0, "extra": 0}
    for e, h, lab in items:
        if lab == "unsure":
            cost += UNSURE
        elif lab in counts:
            cost += SUB
            counts[lab] += 1
            problems.append({"wrong": f"/{e.unit}/ said as /{h['p'] if h else ''}/",
                             "missing": f"/{e.unit}/ missing",
                             "extra": f"extra /{h['p'] if h else ''}/"}[lab])
    n = max(1, len(expected))
    return {"word": w["word"], "start": w["start"], "end": w["end"], "checked": True,
            "expected": "".join(expected), "heard": "".join(heard), "sounds": len(expected), **counts,
            "score": round(max(0.0, 1 - cost / n), 2), "problems": problems}


def summary(results: list[dict]) -> dict:
    checked = [r for r in results if r["checked"]]
    flagged = [r for r in checked if flag(r)]
    sounds = sum(r["sounds"] for r in checked)
    return {
        "words_checked": len(checked),
        "score": round(float(np.mean([r["score"] for r in checked])), 3) if checked else None,
        "flagged": len(flagged),
        "not_checked": sorted({r["word"] for r in results if not r["checked"]}),
        "sounds": sounds,
        "model": "wav2vec2-lv-60-espeak-cv-ft + CMUdict (American English)",
    }


def flag(r: dict) -> str | None:
    """Severity for a word that sounded wrong, or None. Never "must": this check is the
    least certain one (the phoneme model can mishear too)."""
    if not r.get("checked") or not r["problems"]:
        return None
    hard = len(r["problems"])
    if hard >= 3 or (hard >= 2 and r["score"] < 0.6):
        return "should"
    # one wrong sound counts; one missing or extra sound alone is too often fast speech
    if hard >= 2 or (r.get("wrong", 0) >= 1 and r["score"] < 0.7):
        return "nice"
    return None
