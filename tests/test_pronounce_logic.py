"""Pronunciation scoring logic (no models: the sounds 'heard' are written by hand)."""

from __future__ import annotations

import numpy as np

from audio_ears import pronounce as pr
from audio_ears import script as scr

CMU_TEXT = """\
three TH R IY1
friends F R EH1 N D Z
wednesday W EH1 N Z D EY2
water W AO1 T ER0
water(2) W AA1 T ER0
share SH EH1 R
arrive ER0 AY1 V
arrive(2) AH0 R AY1 V
the DH AH0
the(2) DH IY0
went W EH1 N T
home HH OW1 M
on AA1 N
cat K AE1 T  # a comment
well W EH1 L
known N OW1 N
"""
CMU = pr.parse_dictionary(CMU_TEXT)


def heard(units: str, t0: float = 0.0, step: float = 0.08) -> list[dict]:
    return [{"p": u, "t": round(t0 + k * step, 3), "alts": {u: 0.9}} for k, u in enumerate(units.split())]


def words(*items) -> list[dict]:
    """("three", 0.0, 0.4) … → checkable word dicts."""
    return [{"word": w, "start": a, "end": b, "check": w.lower() not in pr.FUNCTION_WORDS}
            for w, a, b in items]


def score(ws, phones: str):
    decoded = [{"start": 0.0, "end": 10.0, "phones": pr.canonical(heard(phones))}]
    return {r["word"]: r for r in pr.score_words(ws, decoded, CMU)}


# --------------------------------------------------------------------------- units and dictionary


def test_parse_dictionary_keeps_variants_and_drops_comments():
    assert CMU["water"] == [["W", "AO1", "T", "ER0"], ["W", "AA1", "T", "ER0"]]
    assert CMU["cat"] == [["K", "AE1", "T"]]


def test_cmu_units_stress_and_schwa():
    assert pr.cmu_units(["DH", "AH0"]) == [("ð", None), ("ə", 0)]
    assert pr.cmu_units(["K", "AH1", "T"])[1] == ("ʌ", 1)


def test_canonical_joins_r_only_when_it_closes_a_syllable():
    butter = pr.cmu_units(["B", "AH1", "T", "AH0", "R"])
    assert [u for u, _ in butter] == ["b", "ʌ", "t", "ɝ"]
    arrive = pr.cmu_units(["AH0", "R", "AY1", "V"])
    assert [u for u, _ in arrive] == ["ə", "ɹ", "aɪ", "v"]
    h = pr.canonical(heard("h ə ɹ d"))
    assert [x["p"] for x in h] == ["h", "ɝ", "d"]


def test_token_units_split_joined_symbols():
    assert pr.token_units("ɑːɹ") == ["ɑ", "ɹ"]
    assert pr.token_units("iː") == ["i"]
    assert pr.token_units("θ") == ["θ"]
    assert pr.token_units("x") == [pr.UNKNOWN]


def test_pronunciations_special_cases():
    assert len(pr.pronunciations("Water,", CMU)) == 2
    assert pr.pronunciations("cat's", CMU)[0][-1][0] == "s"
    assert [u for u, _ in pr.pronunciations("well-known", CMU)[0]] == ["w", "ɛ", "l", "n", "oʊ", "n"]
    assert [u for u, _ in pr.pronunciations("cats", CMU)[0]] == ["k", "æ", "t", "s"]
    assert [u for u, _ in pr.pronunciations("friendses", CMU)[0]][-2:] == ["ɪ", "z"]
    assert pr.pronunciations("13th", CMU) == []
    assert pr.pronunciations("Phaethon", CMU) == []


# --------------------------------------------------------------------------- scoring


def test_correct_sentence_has_no_problems():
    ws = words(("three", 0.0, 0.3), ("friends", 0.3, 0.8), ("went", 0.8, 1.1), ("home", 1.1, 1.5))
    r = score(ws, "θ ɹ i f ɹ ɛ n d z w ɛ n t h oʊ m")
    assert all(x["score"] == 1.0 and not x["problems"] for x in r.values())
    assert not any(pr.flag(x) for x in r.values())


def test_wrong_sound_is_named():
    ws = words(("three", 0.0, 0.3), ("friends", 0.3, 0.8))
    r = score(ws, "t ɹ i f ɹ ɛ n d z")
    assert r["three"]["problems"] == ["/θ/ said as /t/"]
    assert pr.flag(r["three"]) == "nice"
    assert pr.flag(r["friends"]) is None


def test_spelling_pronunciation_is_a_should_fix():
    ws = words(("Wednesday", 0.0, 0.8), ("home", 0.8, 1.2))
    r = score(ws, "w ɛ d n ɛ s d eɪ h oʊ m")
    assert pr.flag(r["Wednesday"]) == "should"
    assert "/z/ said as /s/" in r["Wednesday"]["problems"]
    assert r["Wednesday"]["heard"] == "wɛdnɛsdeɪ"


def test_accents_are_not_errors():
    ws = words(("water", 0.0, 0.5), ("share", 0.5, 0.9))
    # flapped t, "wah-ter" vs "waw-ter", and a dropped r after a vowel
    r = score(ws, "w ɑ ɾ ɝ ʃ ɛ")
    assert not r["water"]["problems"] and not r["share"]["problems"]


def test_best_dictionary_variant_is_used():
    ws = words(("arrive", 0.0, 0.6),)
    r = score(ws, "ə ɹ aɪ v")
    assert r["arrive"]["score"] == 1.0


def test_unknown_word_is_wild_and_listed():
    ws = words(("three", 0.0, 0.3), ("Phaethon.", 0.3, 0.9), ("friends", 0.9, 1.4))
    r = score(ws, "θ ɹ i f eɪ ə θ ɑ n f ɹ ɛ n d z")
    assert r["Phaethon"]["checked"] is False  # listed without its full stop
    assert r["three"]["score"] == 1.0 and r["friends"]["score"] == 1.0
    assert pr.summary(list(r.values()))["not_checked"] == ["Phaethon"]


def test_single_missing_sound_is_not_flagged():
    ws = words(("friends", 0.0, 0.5),)
    r = score(ws, "f ɹ ɛ n z")
    assert r["friends"]["problems"] == ["/d/ missing"]
    assert pr.flag(r["friends"]) is None


def test_unsure_sound_costs_less_and_is_not_reported():
    ws = words(("cat", 0.0, 0.4),)
    phones = [{"p": "k", "t": 0.0, "alts": {"k": 0.9}},
              {"p": "ɛ", "t": 0.1, "alts": {"ɛ": 0.6, "æ": 0.35}},
              {"p": "t", "t": 0.2, "alts": {"t": 0.9}}]
    r = pr.score_words(ws, [{"start": 0, "end": 1, "phones": phones}], CMU)[0]
    assert r["problems"] == [] and 0.8 < r["score"] < 1.0


def test_words_go_to_the_sentence_that_holds_them():
    ws = words(("three", 0.1, 0.4), ("home", 5.1, 5.5))
    decoded = [{"start": 0.0, "end": 1.0, "phones": heard("θ ɹ i")},
               {"start": 5.0, "end": 6.0, "phones": heard("h oʊ m", 5.1)}]
    r = {x["word"]: x for x in pr.score_words(ws, decoded, CMU)}
    assert r["three"]["score"] == 1.0 and r["home"]["score"] == 1.0


def test_summary_and_sound_counts():
    ws = words(("three", 0.0, 0.3), ("friends", 0.3, 0.8))
    r = list(score(ws, "t ɹ i f ɹ ɛ n d z").values())
    s = pr.summary(r)
    assert s["words_checked"] == 2 and s["flagged"] == 1 and s["sounds"] == 9


# --------------------------------------------------------------------------- which words


def _analysis(heard_words):
    return {"sentences": [{"words": [{"word": w, "start": a, "end": b, "probability": p}
                                     for w, a, b, p in heard_words]}]}


def test_checkable_words_with_a_script():
    a = _analysis([(" The", 0.0, 0.2, 0.9), (" cat", 0.2, 0.5, 0.9), (" went", 0.5, 0.8, 0.9),
                   (" 12", 0.8, 1.2, 0.9), (" NASA", 1.2, 1.6, 0.9), (" hom", 1.6, 2.0, 0.9)])
    m = scr.compare("The cat went 12 NASA home", [w for s in a["sentences"] for w in s["words"]])
    got = {w["word"]: w["check"] for w in pr.checkable_words(a, m["pairs"])}
    assert got == {"The": False, "cat": True, "went": True, "12": False, "NASA": False, "hom": False}


def test_checkable_words_without_a_script_skip_unclear_words():
    a = _analysis([(" cat", 0.0, 0.3, 0.9), (" went", 0.3, 0.6, 0.3), (" 13th,", 0.6, 1.0, 0.9)])
    got = {w["word"]: w["check"] for w in pr.checkable_words(a)}
    assert got == {"cat": True, "went": False, "13th,": False}


# --------------------------------------------------------------------------- model output


def test_runs_to_phones_reads_ctc_runs():
    tokens = ["<pad>", "k", "æ", "t", "ɑːɹ"]
    units = sorted(pr.UNITS)
    fold = np.zeros((len(tokens), len(units)), dtype=np.float32)
    for i, t in enumerate(tokens[1:], 1):
        fold[i, units.index(pr.token_units(t)[0])] = 1
    seq = [1, 1, 0, 2, 0, 3, 3, 4]
    probs = np.full((len(seq), len(tokens)), 0.01, dtype=np.float32)
    for f, k in enumerate(seq):
        probs[f, k] = 0.96
    out = pr.runs_to_phones(probs, tokens, 0, fold, units, offset=1.0)
    assert [x["p"] for x in out] == ["k", "æ", "t", "ɑ", "ɹ"]
    assert out[0]["t"] == 1.02 and out[0]["alts"]["k"] > 0.9


def test_spans_for_pads_and_splits_long_sentences():
    spans = pr.spans_for([{"start": 1.0, "end": 2.0}, {"start": 10.0, "end": 75.0}], duration=80)
    assert spans[0] == (0.7, 2.3)
    assert len(spans) == 4 and all(b - a <= pr.CLIP_MAX for a, b in spans)
