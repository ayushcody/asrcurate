"""Text normalization and script analysis for Indic + English transcripts.

Two forms of every transcript are kept:
  * `text`            — what goes into the dataset: NFC, cleaned whitespace, punctuation kept
  * `text_normalized` — for comparing hypotheses: no punctuation, ASCII digits,
                        no zero-width joiners, Latin lower-cased
Script checks never "fix" a transcript by transliterating it; a wrong-script
transcript is evidence that the model misheard or mis-identified the language.
"""
from __future__ import annotations

import re
import unicodedata

ISO3 = {  # ISO 639-1 (our labels) -> ISO 639-3 (MMS labels / adapters)
    "as": "asm", "bn": "ben", "brx": "brx", "doi": "dgo", "en": "eng", "gu": "guj", "hi": "hin",
    "kn": "kan", "kok": "kok", "ks": "kas", "mai": "mai", "ml": "mal", "mni": "mni", "mr": "mar",
    "ne": "npi", "or": "ory", "pa": "pan", "sa": "san", "sat": "sat", "sd": "snd", "ta": "tam",
    "te": "tel", "ur": "urd",
}
ISO3_ALT = {"nep": "ne", "ori": "or", "gom": "kok", "knn": "kok", "mai": "mai"}
WHISPER_LANGS = {"as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "ne", "pa", "sa", "sd", "ta", "te", "ur"}  # Whisper-supported

# Unicode character-name prefixes per script
SCRIPT_PREFIX = {
    "Devanagari": "DEVANAGARI", "Bengali": "BENGALI", "Gujarati": "GUJARATI", "Gurmukhi": "GURMUKHI",
    "Oriya": "ORIYA", "Tamil": "TAMIL", "Telugu": "TELUGU", "Kannada": "KANNADA", "Malayalam": "MALAYALAM",
    "Arabic": "ARABIC", "Latin": "LATIN", "Ol_Chiki": "OL CHIKI",
}
_ZW = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_INDIC_DIGIT_BASES = [0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66, 0x06F0, 0x0660, 0x1C50]
_DIGITS = {base + i: str(i) for base in _INDIC_DIGIT_BASES for i in range(10)}


def clean(text: str) -> str:
    """Dataset form: NFC, single spaces, no control characters."""
    t = unicodedata.normalize("NFC", text or "")
    t = "".join(ch for ch in t if unicodedata.category(ch)[0] != "C" or ch in "‌‍")
    return re.sub(r"\s+", " ", t).strip()


def normalize(text: str) -> str:
    """Comparison form: punctuation and symbols removed, digits ASCII, Latin lower-cased."""
    t = clean(text).translate(_ZW).translate(_DIGITS)
    out = []
    for ch in t:
        cat = unicodedata.category(ch)
        if cat[0] in "PS":
            out.append(" ")
        else:
            out.append(ch.lower() if "LATIN" in unicodedata.name(ch, "") else ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def script_of(ch: str) -> str | None:
    if not (ch.isalpha() or unicodedata.category(ch) in ("Mn", "Mc")):
        return None
    name = unicodedata.name(ch, "")
    for script, prefix in SCRIPT_PREFIX.items():
        if name.startswith(prefix):
            return script
    return "Other"


def script_profile(text: str, expected: str) -> dict:
    """Shares of letters in the expected script, in Latin, and in any other script."""
    counts: dict[str, int] = {}
    for ch in text:
        s = script_of(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    total = sum(counts.values())
    if total == 0:
        return {"letters": 0, "expected_share": 0.0, "latin_share": 0.0, "wrong_share": 0.0, "dominant": None}
    exp = counts.get(expected, 0)
    lat = counts.get("Latin", 0) if expected != "Latin" else 0
    return {
        "letters": total,
        "expected_share": round(exp / total, 4),
        "latin_share": round(lat / total, 4),
        "wrong_share": round((total - exp - lat) / total, 4),
        "dominant": max(counts, key=counts.get),
    }


def words(text: str) -> list[str]:
    return normalize(text).split()


def repetition_stats(text: str) -> dict:
    w = words(text)
    if not w:
        return {"n_words": 0, "unique_ratio": 1.0, "max_trigram_repeats": 0, "longest_word": 0, "max_char_run": 0,
                "max_unit_repeats": 1}
    tri = {}
    for i in range(len(w) - 2):
        k = tuple(w[i:i + 3])
        tri[k] = tri.get(k, 0) + 1
    flat = normalize(text).replace(" ", "")
    runs = [len(m.group(0)) for m in re.finditer(r"(.)\1*", flat)]
    # a short unit repeated many times inside words: "ક્ક્ક્ક્" (consonant+virama), "హహహహ"
    units = [len(m.group(0)) // len(m.group(1)) for m in re.finditer(r"(.{1,4}?)\1{2,}", flat)]
    return {
        "n_words": len(w),
        "unique_ratio": round(len(set(w)) / len(w), 4),
        "max_trigram_repeats": max(tri.values()) if tri else 1,
        "longest_word": max(len(x) for x in w),
        "max_char_run": max(runs) if runs else 0,
        "max_unit_repeats": max(units) if units else 1,
    }


def cer(ref: str, hyp: str) -> float:
    """Character error rate on normalized text, spaces removed (robust to word-splitting
    differences between models, which are common in agglutinative languages)."""
    import jiwer

    r, h = normalize(ref).replace(" ", ""), normalize(hyp).replace(" ", "")
    if not r and not h:
        return 0.0
    if not r:
        return 1.0
    return min(1.0, float(jiwer.cer(r, h)))


def wer(ref: str, hyp: str) -> float:
    import jiwer

    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return min(1.0, float(jiwer.wer(r, h)))


# ----------------------------------------------------------------------------- phonetic agreement
# Two ASR systems that heard the same words still disagree on spelling (vowel length,
# gemination, aspiration, word splits) and on script (English words written in Latin by
# one model, transliterated by the other). Native-script CER counts all of that as error.
# The phonetic key compares what was *heard*: romanize every script (ISO 15919), drop
# vowels, aspiration and diacritics, merge voiced/unvoiced pairs, collapse doubles.
# On this corpus, keys of mismatched segments differ by CER >= 0.6 (1st percentile), so a
# key CER of 0.25 is far outside chance agreement.
_SCHEMES = None
_EQ = str.maketrans({"g": "k", "j": "c", "d": "t", "b": "p", "w": "v", "z": "c", "f": "p", "q": "k", "x": "k"})


def romanize(text: str) -> str:
    global _SCHEMES
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    if _SCHEMES is None:
        _SCHEMES = {"Devanagari": sanscript.DEVANAGARI, "Bengali": sanscript.BENGALI,
                    "Gujarati": sanscript.GUJARATI, "Gurmukhi": sanscript.GURMUKHI, "Oriya": sanscript.ORIYA,
                    "Tamil": sanscript.TAMIL, "Telugu": sanscript.TELUGU, "Kannada": sanscript.KANNADA,
                    "Malayalam": sanscript.MALAYALAM}
    out, run, cur = [], [], None

    def flush():
        if run:
            s = "".join(run)
            out.append(transliterate(s, _SCHEMES[cur], sanscript.ISO) if cur in _SCHEMES else s)

    for ch in normalize(text):
        sc = script_of(ch) or cur
        if sc != cur:
            flush()
            run, cur = [], sc
        run.append(ch)
    flush()
    return "".join(out)


def phonetic_key(text: str) -> str:
    r = romanize(text).replace("ṁ", "n").replace("ṃ", "n")
    r = "".join(c for c in unicodedata.normalize("NFKD", r) if not unicodedata.combining(c)).lower()
    r = re.sub(r"[^a-z]", "", r).replace("h", "").translate(_EQ)
    r = re.sub(r"[aeiouy]", "", r)
    return re.sub(r"(.)\1+", r"\1", r)


def key_cer(ref_key: str, hyp_key: str) -> float:
    import jiwer

    if not ref_key and not hyp_key:
        return 0.0
    if not ref_key:
        return 1.0
    return min(1.0, float(jiwer.cer(ref_key, hyp_key)))


def phonetic_cer(ref: str, hyp: str) -> float:
    return key_cer(phonetic_key(ref), phonetic_key(hyp))


def prefix_cer(ref: str, partial: str) -> tuple[float, float]:
    """Agreement of a *partial* hypothesis (truncated, or cut before a loop) with the
    matching prefix of the reference. Returns (key CER, fraction of the reference covered)."""
    rk, pk = phonetic_key(ref), phonetic_key(partial)
    if not rk or not pk:
        return 1.0, 0.0
    best = (1.0, 0.0)
    for n in range(max(1, int(len(pk) * 0.7)), min(len(rk), int(len(pk) * 1.3) + 1) + 1):
        c = key_cer(rk[:n], pk)
        if c < best[0]:
            best = (c, n / len(rk))
    return round(best[0], 4), round(min(1.0, best[1]), 4)


def _semiglobal(w: str, c: str) -> tuple[int, int, int]:
    """Edit distance of all of `w` against the best substring c[start:end] (free end gaps in c).
    Returns (cost, start, end); ties prefer the later end."""
    n = len(c)
    pc, ps = [0] * (n + 1), list(range(n + 1))
    for i, wc in enumerate(w, 1):
        cc, cs = [i], [0]
        for j in range(1, n + 1):
            best, st = pc[j - 1] + (wc != c[j - 1]), ps[j - 1]
            if pc[j] + 1 < best:
                best, st = pc[j] + 1, ps[j]
            if cc[j - 1] + 1 < best:
                best, st = cc[j - 1] + 1, cs[j - 1]
            cc.append(best)
            cs.append(st)
        pc, ps = cc, cs
    end = min(range(n + 1), key=lambda j: (pc[j], -j))
    return pc[end], ps[end], end


def _anchored(w: str, c: str) -> int:
    """Edit distance of all of `w` against a prefix of c (start fixed, free end)."""
    n = len(c)
    pc = list(range(n + 1))
    for i, wc in enumerate(w, 1):
        cc = [i]
        for j in range(1, n + 1):
            cc.append(min(pc[j - 1] + (wc != c[j - 1]), pc[j] + 1, cc[j - 1] + 1))
        pc = cc
    return min(pc)


def edge_overhang(wkey: str, ckey: str, margin: float = 0.5, min_len: int = 20) -> dict | None:
    """Phonetic-key characters a checker has BEFORE (head) / AFTER (tail) the stretch that matches
    the writer. The writer is aligned inside the checker with free end gaps; an overhang only
    counts if forcing the alignment to start (end) at the checker's edge costs at least
    margin x overhang extra edits - a missing middle word makes the free alignment slide, and
    that must not read as a missing opening."""
    if len(wkey) < min_len or len(ckey) < 10:
        return None
    cost, s, e = _semiglobal(wkey, ckey)
    head, tail = s, len(ckey) - e
    if head and _anchored(wkey, ckey) - cost < margin * head:
        head = 0
    if tail and _anchored(wkey[::-1], ckey[::-1]) - cost < margin * tail:
        tail = 0
    return {"core": cost / len(wkey), "head": head, "tail": tail}


def trim_loop(text: str, min_repeats: int = 3) -> str:
    """Cut a hypothesis before a trailing repetition loop ("... naavu naavu naavu ...")."""
    w = clean(text).split()
    for i in range(len(w)):
        for n in (1, 2, 3):
            unit = w[i:i + n]
            if len(unit) < n:
                continue
            reps, j = 0, i
            while w[j:j + n] == unit:
                reps, j = reps + 1, j + n
            if reps >= min_repeats and len(w) - j <= n:  # loop runs to the end
                return " ".join(w[:i])
    return clean(text)
