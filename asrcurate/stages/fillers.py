"""Stage 7 — fillers and backchannels: set them aside, don't throw them away.

Conversation is full of "hmm", "aa", "um" (fillers) and "haan", "accha", "ok", "hā barābara",
"āmā" (backchannels). They are poor training data for a plain ASR model (one or two words, too
short to verify, and agreement on them is near chance), so before this stage they were rejected
or queued for a human. But they are real speech and valuable on their own: for disfluency and
turn-taking models, for teaching an ASR model to transcribe them instead of hallucinating, and
as evidence of what the pipeline saw. So they get their own outcome, `filler`, and their own
export folder, instead of `rejected`.

How a segment is identified:
  1. Text. The transcript is romanized (ISO 15919, any Indic script), accents stripped and
     elongations collapsed ("hmmmm" -> "hmm"), then every word must be a known filler or
     backchannel token (one lexicon for all languages, plus Urdu script), allowing a few
     function words around a core token ("thīka hai", "hā jī"), at most `max_words` words.
     A transcript only one model produced must be backed by a second model's hypothesis.
  2. Clips too short for the main pipeline (under 1 s, dropped at segmentation before any
     model heard them) get a quick IndicConformer decode in the speaker's own language
     (from that speaker's other turns), then the same text test. Their evidence is marked
     `quick_decode`: one model, unverified.
  3. Only segments that were rejected or queued *for being short or uncertain* move to
     `filler`. Unusable audio (distorted, clipped, overlapped) stays rejected; accepted fillers
     stay accepted and are only tagged; a person's decision is never changed.

Every segment with text gets `content_type` (speech / filler / backchannel); moved segments
keep `status_before_filler` and `reasons_before_filler` for the audit trail.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

from ..common import Stage, load_audio, log
from ..textnorm import clean, normalize, romanize

FILLER = {"a", "aa", "ah", "aah", "ahh", "e", "eh", "ee", "ae", "u", "uh", "uhh", "um", "umm", "uhm", "hm", "hmm",
          "mm", "m", "hum", "hun", "hamm", "o", "oh", "ohh", "er", "erm", "ہمم", "ہوں"}
# "hama" is "hm" written in Gujarati, Bengali, Tamil... script, but "हम" ("we") in Hindi
FILLER_NOT_HINDI = {"hama"}
BACKCHANNEL = {"ha", "haa", "ham", "han", "haan", "hya", "hyam", "hyan", "haji", "hanji", "ji", "jee", "acha", "accha",
               "achha", "acca", "thik", "thika", "thek", "sahi", "barabara", "barabar", "baram", "ok", "oke", "okay",
               "okey", "ho", "hau", "haudu", "houdu", "havdu", "avunu", "avnu", "sare", "sari", "cari", "seri", "ama", "aama",
               "bilkul", "bilkula",
               "amam", "right", "yes", "yeah", "ya", "yep", "yup", "sure", "exactly", "correct", "nice", "alright",
               "aha", "oho", "ہاں", "جی", "اچھا", "ٹھیک"}
FUNCTION = {"hai", "he", "ache", "ace", "aache", "che", "chhe", "na", "ne", "to", "re", "bhai", "sir", "madam", "haina",
            "ہے"}

# reasons that only say "too short / too uncertain to verify": a filler with these is set aside, not dropped
SOFT = {"too_short", "low_confidence_score", "implausible_speaking_rate", "speaking_rate_outlier",
        "agreement_near_chance", "score_in_review_band", "agreement_above_accept_threshold", "partially_verified",
        "single_model_only", "lid_ctc_conflict", "lid_models_disagree", "lid_uncertain", "lid_checker_disagrees",
        "whisper_low_confidence", "verifier_unusable", "lid_from_prior", "overlap_detected"}


def tokens(text: str) -> list[str]:
    """Script-free tokens: romanized, accents stripped, elongations collapsed."""
    r = unicodedata.normalize("NFD", romanize(normalize(text or "")).lower())
    r = "".join(ch for ch in r if unicodedata.category(ch) != "Mn")
    r = re.sub(r"[^a-z\u0600-\u06ff ]", "", r)
    r = re.sub(r"(.)\1{2,}", r"\1\1", r)
    # an Indic final consonant romanizes with its inherent vowel ("उम्म" -> "umma"): drop it, for
    # filler sounds only ("हम", "we", -> "hama" must not become "ham", "yes")
    return [w[:-1] if w not in FILLER | BACKCHANNEL | FUNCTION and w.endswith("a") and w[:-1] in FILLER else w
            for w in r.split()]


def classify(text: str, max_words: int = 4, lang: str | None = None) -> str | None:
    """'filler', 'backchannel' or None (ordinary speech, or nothing)."""
    t = tokens(text)
    hindi_like = lang in ("hi", "ur", "mr") or (lang is None and any("\u0900" <= c <= "\u097f" or "\u0600" <= c <= "\u06ff"
                                                                    for c in text or ""))
    filler = FILLER | (set() if hindi_like else FILLER_NOT_HINDI)
    if not t or len(t) > max_words:
        return None
    if any(w not in filler and w not in BACKCHANNEL and w not in FUNCTION for w in t):
        return None
    core = [w for w in t if w in filler or w in BACKCHANNEL]
    if not core:
        return None
    if any(w in FUNCTION for w in t) and not any(w in BACKCHANNEL for w in t):
        return None          # "આ એ તો છે" ("this is that"): a bare vowel plus function words is a sentence
    return "backchannel" if any(w in BACKCHANNEL for w in core) else "filler"


class Fillers(Stage):
    name = "fillers"
    config_sections = ("fillers",)
    upstream = "decide"
    code_deps = ("textnorm",)

    def speaker_langs(self, rows):
        """Each speaker's (else recording's) main language, from turns that have one."""
        spk, rec = defaultdict(Counter), defaultdict(Counter)
        for r in rows:
            if r.get("lang") and r["status"] in ("accepted", "review"):
                spk[r.get("speaker_local")][r["lang"]] += r["duration"]
                rec[r["segment_id"].split("__")[0]][r["lang"]] += r["duration"]
        def lang_of(r):
            for table, key in ((spk, r.get("speaker_local")), (rec, r["segment_id"].split("__")[0])):
                if table.get(key):
                    return table[key].most_common(1)[0][0]
            return None
        return lang_of

    def quick_decode(self, rows):
        from .asr import INDICCONFORMER_LANGS, Transcribe
        f = self.cfg["fillers"]
        lang_of = self.speaker_langs(rows)
        todo, audio = [], {}
        work = self.cfg.p("work_dir")
        for r in rows:
            if r["status"] == "rejected" and r.get("decision_reasons") == ["too_short"] and r["duration"] >= f["min_sec"]:
                lang = lang_of(r)
                if lang in INDICCONFORMER_LANGS:
                    todo.append({"segment_id": r["segment_id"], "lang": lang, "hyps": {}})
                    audio[r["segment_id"]] = load_audio(work / r["audio_path"], start=r["start"], end=r["end"])
        if not todo:
            return {}
        log.info("fillers: quick IndicConformer decode of %d clips too short for the main pipeline", len(todo))
        t = Transcribe(self.cfg)
        t.indicconformer(todo, audio)
        return {x["segment_id"]: (x["lang"], x["hyps"].get("indicconformer", {}).get("text", "")) for x in todo}

    def run(self, rows):
        f = self.cfg["fillers"]
        if not f.get("enabled", True):
            return rows
        quick = self.quick_decode(rows) if f.get("quick_decode", True) else {}
        moved, tagged = Counter(), Counter()
        for r in rows:
            q = quick.get(r["segment_id"])
            if q:
                r["quick_lang"], r["quick_text"] = q
            text = r.get("text") or (q[1] if q else None)
            if not text:
                continue
            lang = r.get("lang") or (q[0] if q else None)
            kind = classify(text, f["max_words"], lang)
            r["content_type"] = kind or "speech"
            if not kind:
                continue
            r["filler_type"] = kind
            if r.get("text"):
                others = [h.get("text", "") for m, h in (r.get("hyps") or {}).items() if m != r.get("text_source")]
                r["filler_evidence"] = "verified" if r["status"] == "accepted" else (
                    "two_models" if any(classify(o, f["max_words"], lang) for o in others) else "one_model")
            else:
                r["filler_evidence"] = "quick_decode"
            tagged[kind] += 1
            reasons = set(r.get("decision_reasons") or [])
            if (r["status"] in ("rejected", "review") and not r.get("human_verified") and reasons <= SOFT
                    and r["duration"] <= f["max_sec"] and r["filler_evidence"] != "one_model"):
                r["status_before_filler"], r["reasons_before_filler"] = r["status"], sorted(reasons)
                if not r.get("text"):
                    r.update(text=clean(q[1]), text_normalized=normalize(q[1]), lang=q[0],
                             text_source="indicconformer (quick)")
                r.update(status="filler", decision_reasons=[f"{kind}_only"])
                r.pop("review_priority", None)
                moved[(r["status_before_filler"], kind)] += 1
        self.summary = {"tagged": dict(tagged), "moved": {f"{a}->{k}": n for (a, k), n in moved.items()},
                        "quick_decoded": len(quick)}
        log.info("fillers: tagged %s; set aside instead of rejected/review: %s", dict(tagged), self.summary["moved"])
        return rows

    def extra_meta(self):
        return getattr(self, "summary", {})
