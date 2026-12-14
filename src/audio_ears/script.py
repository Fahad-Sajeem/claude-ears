"""Compare a script (or lyrics) with what was actually said.

Both texts are turned into the same plain tokens first: lower case, no punctuation,
contractions expanded ("don't" → "do not"), numbers as digits ("twenty twenty-six",
"2,026" and "2026" all become "2026"), "$5" → "5 dollars", "%" → "percent", and
acronyms spelled letter by letter ("N-A-S-A") joined into one token. A word-level diff
then lists what is missing, extra or changed, ranked by how much it changes the meaning.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass

# --------------------------------------------------------------------------- word lists

UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9}
TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}
NUMBER_WORDS = set(UNITS) | set(TEENS) | set(TENS) | set(SCALES)
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
            "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
            "nineteenth": 19, "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
            "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90, "hundredth": 100}

NEGATIONS = {"not", "no", "never", "none", "nothing", "nobody", "neither", "nor", "without", "cannot"}
SMALL_WORDS = {"a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for", "by", "with",
               "is", "are", "was", "it", "that", "this", "so", "just", "very", "really", "then",
               "well", "oh", "okay", "ok", "also", "as", "be", "will", "can", "do", "we", "you", "i"}
FILLERS = {"um", "uh", "er", "erm", "ah", "hmm", "mm", "uhm", "like"}
CURRENCY = {"$": "dollars", "€": "euros", "£": "pounds"}
SYMBOLS = {"%": "percent", "&": "and", "+": "plus", "$": "dollars", "€": "euros", "£": "pounds"}
BIG = {"thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
PLURALS = {"dollar": "dollars", "euro": "euros", "pound": "pounds", "cent": "cents"}
# Written titles → how they are said, so "Mrs." in one text and "missus" in the other match
SPOKEN = {"mr": "mister", "mrs": "missus", "dr": "doctor", "vs": "versus", "etc": "etcetera"}
CONTRACTIONS = [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bcannot\b", "can not"),
    (r"\bshan't\b", "shall not"), (r"n't\b", " not"), (r"'re\b", " are"), (r"'ll\b", " will"),
    (r"'ve\b", " have"), (r"'m\b", " am"), (r"'d\b", " would"),
    (r"\b(it|that|what|there|here|he|she|who|where|how)'s\b", r"\1 is"),
]
NUMBER_RE = re.compile(r"^([$€£]?)(\d[\d,]*(?:\.\d+)?)(%?)$")
ORDINAL_RE = re.compile(r"^(\d+)(st|nd|rd|th)$")
ACRONYM_RE = re.compile(r"^[A-Z]{2,6}s?$")


@dataclass
class Token:
    norm: str  # comparison form
    raw: str  # as written
    kind: str  # "word" | "number" | "acronym"
    start: float | None = None  # seconds (heard tokens only)
    end: float | None = None
    probability: float | None = None
    style: str | None = None  # numbers: cardinal/year/digits/decimal; acronyms: letters/word

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- spelled numbers


def parse_number_words(words: list[str]) -> tuple[str, str] | None:
    """['twenty', 'twenty', 'six'] → ('2026', 'year'); returns (digits, style)."""
    words = [w for w in words if w != "and"]
    if not words or any(w not in NUMBER_WORDS and w != "point" for w in words):
        return None
    if "point" in words:
        k = words.index("point")
        left = parse_number_words(words[:k]) if k else ("0", "cardinal")
        right = words[k + 1:]
        if left is None or not right or any(w not in UNITS for w in right):
            return None
        return left[0] + "." + "".join(str(UNITS[w]) for w in right), "decimal"
    if len(words) >= 2 and all(w in UNITS for w in words):
        return "".join(str(UNITS[w]) for w in words), "digits"
    if any(w in SCALES for w in words):
        total, current = 0, 0
        for w in words:
            if w in UNITS:
                current += UNITS[w]
            elif w in TEENS:
                current += TEENS[w]
            elif w in TENS:
                current += TENS[w]
            elif w == "hundred":
                current = max(1, current) * 100
            else:
                total += max(1, current) * SCALES[w]
                current = 0
        return str(total + current), "cardinal"
    # no scale words: "twenty six" is one group, "nineteen eighty four" two (a year)
    groups: list[int] = []
    for w in words:
        if w in TENS:
            groups.append(TENS[w])
        elif w in TEENS:
            groups.append(TEENS[w])
        elif w in UNITS:
            if groups and groups[-1] >= 20 and groups[-1] % 10 == 0:  # "twenty" + "six"
                groups[-1] += UNITS[w]
            else:
                groups.append(UNITS[w])
    if len(groups) == 1:
        return str(groups[0]), "cardinal"
    return "".join(f"{g:02d}" if i else str(g) for i, g in enumerate(groups)), "year"


# --------------------------------------------------------------------------- tokens


def _expand(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'")
    for pat, rep in CONTRACTIONS:
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    return text


def _pieces(raw: str) -> list[tuple[str, str, str]]:
    """One written word → [(norm, raw, kind)], before number words and letters are joined."""
    raw = raw.strip()
    if raw.strip(".,!?;:") in SYMBOLS:
        return [(SYMBOLS[raw.strip(".,!?;:")], raw, "word")]
    m = NUMBER_RE.match(raw.strip(".,!?;:…\"'()[]"))
    if m:
        cur, num, pct = m.groups()
        out = [(num.replace(",", ""), raw, "number")]
        if cur:
            out.append((CURRENCY[cur], raw, "word"))
        if pct:
            out.append(("percent", raw, "word"))
        return out
    core = raw.strip(".,!?;:…\"'()[]{}«»“”")
    m = ORDINAL_RE.match(core.lower())
    if m:
        return [(m.group(1) + "th", raw, "number")]
    if ACRONYM_RE.match(core):
        return [(core.lower().rstrip("s") if core.endswith("s") and len(core) > 2 else core.lower(), raw, "acronym")]
    if re.fullmatch(r"(?:[A-Z]\.){2,}", core + "." if not core.endswith(".") else core):
        letters = core.replace(".", "")
        return [(letters.lower(), raw, "acronym_letters")]
    if re.fullmatch(r"[A-Z](?:-[A-Z])+", core):
        return [(core.replace("-", "").lower(), raw, "acronym_letters")]
    out = []
    for part in re.split(r"[-–—/]+", core):
        plain = re.sub(r"[^\w']", "", part.lower()).strip("'")
        w = PLURALS.get(plain) or SPOKEN.get(plain) or plain
        if w:
            out.append((w, part if len(re.split(r"[-–—/]+", core)) > 1 else raw, "word"))
    return out


def tokenize(words: list[dict] | str, english: bool = True) -> list[Token]:
    """Script text, or Whisper words [{word, start, end, probability}], → comparison tokens."""
    if isinstance(words, str):
        items = [{"word": w} for w in _expand(words).split()] if english else [{"word": w} for w in words.split()]
    else:
        items = []
        for w in _join_split_numbers(words):
            for piece in (_expand(w["word"]).split() if english else w["word"].split()):
                items.append({**w, "word": piece})
    raw: list[Token] = []
    for it in items:
        for norm, r, kind in _pieces(it["word"]):
            raw.append(Token(norm, r, kind, it.get("start"), it.get("end"), it.get("probability")))
    if not english:
        for t in raw:
            if t.kind.startswith("acronym"):
                t.kind = "word"
        return raw
    # join spelled numbers ("per cent" too) and single capital letters ("N A S A")
    out: list[Token] = []
    i = 0
    while i < len(raw):
        t = raw[i]
        if t.norm in NUMBER_WORDS or (t.norm == "point" and i + 1 < len(raw) and raw[i + 1].norm in UNITS):
            j = i
            while j < len(raw) and (raw[j].norm in NUMBER_WORDS or raw[j].norm == "point"
                                    or (raw[j].norm == "and" and j + 1 < len(raw)
                                        and raw[j + 1].norm in NUMBER_WORDS and j > i)):
                j += 1
            parsed = parse_number_words([x.norm for x in raw[i:j]])
            if parsed and j < len(raw) and raw[j].norm in ORDINALS and ORDINALS[raw[j].norm] < 10 \
                    and parsed[0].isdigit() and int(parsed[0]) % 10 == 0:  # "twenty first"
                parsed = (str(int(parsed[0]) + ORDINALS[raw[j].norm]) + "th", "ordinal")
                j += 1
            if parsed:
                probs = [x.probability for x in raw[i:j] if x.probability is not None]
                out.append(Token(parsed[0], " ".join(x.raw for x in raw[i:j]), "number", raw[i].start,
                                 raw[j - 1].end, min(probs) if probs else None, parsed[1]))
                i = j
                continue
        if t.norm in ORDINALS and t.norm != "second":  # "second" is usually time
            out.append(Token(f"{ORDINALS[t.norm]}th", t.raw, "number", t.start, t.end, t.probability, "ordinal"))
            i += 1
            continue
        if t.kind == "acronym_letters":
            out.append(Token(t.norm, t.raw, "acronym", t.start, t.end, t.probability, "letters"))
            i += 1
            continue
        if len(t.raw.strip(".,")) == 1 and t.raw.strip(".,").isupper() and t.raw.strip(".,") != "I":
            j = i
            while j < len(raw) and len(raw[j].raw.strip(".,-")) == 1 and raw[j].raw.strip(".,-").isupper():
                j += 1
            if j - i >= 2:
                probs = [x.probability for x in raw[i:j] if x.probability is not None]
                out.append(Token("".join(x.norm for x in raw[i:j]), " ".join(x.raw for x in raw[i:j]),
                                 "acronym", raw[i].start, raw[j - 1].end, min(probs) if probs else None,
                                 "letters"))
                i = j
                continue
        if t.norm == "per" and i + 1 < len(raw) and raw[i + 1].norm == "cent":
            out.append(Token("percent", "per cent", "word", t.start, raw[i + 1].end, t.probability))
            i += 2
            continue
        if t.kind == "acronym" and t.style is None:
            t.style = "word"
        out.append(t)
        i += 1
    return _scale_digits(out)


def _join_split_numbers(words: list[dict]) -> list[dict]:
    """Whisper sometimes writes "3,000" as "3" + ",000" or "$4.99" as "$4" + ".99": put them back together."""
    out: list[dict] = []
    for w in words:
        if out and re.fullmatch(r"\s*(,\d{3}|\.\d+)[.,!?;:%]?", w["word"]) and re.search(r"\d$", out[-1]["word"]):
            out[-1] = {**out[-1], "word": out[-1]["word"].rstrip() + w["word"].strip(), "end": w.get("end")}
        else:
            out.append(w)
    return out


def _scale_digits(toks: list[Token]) -> list[Token]:
    """'450 million' / '$450 million' (450, dollars, million) → 450000000 (+ dollars)."""
    out: list[Token] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.kind == "number" and re.fullmatch(r"\d+(\.\d+)?", t.norm):
            cur = toks[i + 1] if i + 1 < len(toks) and toks[i + 1].norm in CURRENCY.values() else None
            k = i + 2 if cur else i + 1
            if k < len(toks) and toks[k].raw.lower().strip(".,!?;:") in BIG:
                value = float(t.norm) * BIG[toks[k].raw.lower().strip(".,!?;:")]
                norm = str(int(value)) if value == int(value) else str(value)
                out.append(Token(norm, f"{t.raw} {toks[k].raw}" if not cur else f"{t.raw} {toks[k].raw}",
                                 "number", t.start, toks[k].end, t.probability, t.style))
                if cur:
                    out.append(cur)
                i = k + 1
                continue
        out.append(t)
        i += 1
    return out


# --------------------------------------------------------------------------- the diff


@dataclass
class Difference:
    kind: str  # "missing" | "extra" | "changed"
    script: str  # script words involved ("" for extra)
    heard: str  # heard words involved ("" for missing)
    time: float | None
    end: float | None
    severity: str  # "must" | "should" | "nice"
    reason: str
    context: str  # a few script words around it
    heard_probability: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _similar(a: str, b: str) -> bool:
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def _severity(kind: str, s: list[Token], h: list[Token]) -> tuple[str, str]:
    toks = s + h
    norms = {t.norm for t in toks}
    if any(t.kind == "number" for t in toks):
        return "must", "a number differs"
    if norms & NEGATIONS:
        return "must", "a negation (not/no/never…) differs, which can flip the meaning"
    if kind == "extra" and norms <= FILLERS:
        return "nice", "filler word"
    if kind == "changed" and s and h and "".join(t.norm for t in s) == "".join(t.norm for t in h):
        return "nice", "written as one word vs two (same words)"
    if kind == "changed" and len(s) == 1 and len(h) == 1 and _similar(s[0].norm, h[0].norm):
        return "nice", "spelling or a near-identical word (may be the transcriber)"
    if max(len(s), len(h)) >= 3:
        return "must", f"{max(len(s), len(h))} words in a row differ"
    if norms <= SMALL_WORDS | FILLERS:
        return "nice", "small word only"
    return "should", "a word differs"


def _join_raw(toks: list[Token]) -> str:
    """Written form of some tokens, without repeating a word that made two tokens ("12%")."""
    out: list[str] = []
    for t in toks:
        if not out or t.raw not in out[-1]:
            out.append(t.raw)
    return " ".join(out)


def compare(script_text: str, heard_words: list[dict], language: str | None = "en") -> dict:
    """Diff a script against Whisper's words. Returns differences, accuracy and the
    script↔heard token alignment (used by the number/acronym reading check)."""
    english = (language or "en") == "en"
    s = tokenize(script_text, english)
    h = tokenize(heard_words, english)
    sm = difflib.SequenceMatcher(None, [t.norm for t in s], [t.norm for t in h], autojunk=False)
    diffs: list[Difference] = []
    pairs: list[tuple[Token, list[Token]]] = []  # script token → heard tokens at that spot
    errors = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        st, ht = s[i1:i2], h[j1:j2]
        if op == "equal":
            pairs += [(a, [b]) for a, b in zip(st, ht)]
            continue
        errors += max(len(st), len(ht))
        kind = {"replace": "changed", "delete": "missing", "insert": "extra"}[op]
        if op == "replace":
            pairs += [(a, ht) for a in st]
        sev, reason = _severity(kind, st, ht)
        if ht:
            t0, t1 = ht[0].start, ht[-1].end
        else:  # missing: place it between the neighbouring heard words
            prev = h[j1 - 1] if j1 > 0 else None
            nxt = h[j1] if j1 < len(h) else None
            t0 = prev.end if prev else (nxt.start if nxt else None)
            t1 = nxt.start if nxt else t0
        probs = [t.probability for t in ht if t.probability is not None]
        ctx = _join_raw(s[max(0, i1 - 4):min(len(s), i2 + 4)])
        diffs.append(Difference(kind, _join_raw(st), _join_raw(ht), t0, t1,
                                sev, reason, ctx, min(probs) if probs else None))
    return {
        "script_words": len(s),
        "heard_words": len(h),
        "accuracy": round(max(0.0, 1 - errors / max(1, len(s))), 3),
        "differences": [d.to_dict() for d in diffs],
        "pairs": pairs,
    }


# --------------------------------------------------------------------------- readings


def _year_words(digits: str) -> str:
    from num2words import num2words

    return num2words(int(digits), to="year")


def looks_like_year(digits: str) -> bool:
    return digits.isdigit() and len(digits) == 4 and 1100 <= int(digits) <= 2099


def reading_targets(pairs: list[tuple[Token, list[Token]]]) -> list[dict]:
    """Script numbers and acronyms with the time they were heard, for a closer listen."""
    out = []
    for st, hts in pairs:
        if st.kind not in ("number", "acronym") or not hts:
            continue
        times = [t for t in hts if t.start is not None]
        if not times:
            continue
        out.append({"script": st.raw.strip(".,!?;:\"'()"), "norm": st.norm, "kind": st.kind,
                    "start": times[0].start, "end": times[-1].end})
    return out


SUBUNITS = {"cents", "cent", "pence", "penny"}


def _money_values(toks: list[Token]) -> set[str]:
    """Amounts said with their units: "4 dollars and 99 cents" → {"4.99"}; "99 cents" → {"0.99"}."""
    out: set[str] = set()
    n = [t.norm for t in toks]
    for i, t in enumerate(toks):
        if t.kind != "number" or not t.norm.isdigit():
            continue
        if i + 1 < len(n) and n[i + 1] in CURRENCY.values():
            out.add(t.norm)
            j = i + 2 + (i + 2 < len(n) and n[i + 2] == "and")
            if j + 1 < len(n) and toks[j].kind == "number" and toks[j].norm.isdigit() and n[j + 1] in SUBUNITS:
                out.add(f"{t.norm}.{int(toks[j].norm):02d}")
        elif i + 1 < len(n) and n[i + 1] in SUBUNITS:
            out.add(f"0.{int(t.norm):02d}")
    return out


def judge_reading(target: dict, heard_text: str) -> dict:
    """How a number or acronym was actually spoken, from a digits-free transcript of
    just that moment. Flags wrong values and readings that sound wrong."""
    toks = tokenize(heard_text)
    res = {**target, "heard_as": heard_text.strip(), "style": None, "severity": None, "problem": None}
    if target["kind"] == "number":
        nums = [t for t in toks if t.kind == "number"]
        want = target["norm"]
        hit = next((t for t in nums if t.norm == want), None)
        if hit is None and want in _money_values(toks):  # "four dollars and ninety-nine cents"
            return res
        if hit is None:
            # an ordinal or a value a little different; report what was heard
            res["severity"], res["problem"] = "must", (
                f"heard as \"{heard_text.strip()}\", not {target['script']}" if nums else
                f"could not hear {target['script']} clearly")
            if not nums:
                res["severity"] = "should"
            return res
        res["style"] = hit.style
        if hit.style == "digits" and len(want.replace(".", "")) >= 2 and not want.startswith("0") \
                and len(want) <= 6:
            res["severity"] = "should"
            res["problem"] = (f"read digit by digit (\"{hit.raw}\")"
                              + (f", a year is usually said like \"{_year_words(want)}\"" if looks_like_year(want) else ""))
        if "%" in target["script"] and "percent" not in {t.norm for t in toks}:
            res["severity"] = res["severity"] or "should"
            res["problem"] = (res["problem"] + "; " if res["problem"] else "") + "\"percent\" not heard"
        return res
    # acronym
    hit = next((t for t in toks if t.norm == target["norm"]), None)
    if hit is None:
        res["severity"] = "should"
        res["problem"] = f"heard as \"{heard_text.strip()}\"; could not find {target['script']} in it"
    else:
        res["style"] = hit.style or "word"
    return res
