"""Stage 5 — validation: choose the transcript of record and turn every signal into checks.

Transcript of record (the ASR panel gives 2-4 hypotheses per segment)
  * three or more sane hypotheses: consensus - the hypothesis the most other models agree
    with (phonetic-key CER <= accept_cer); ties go to the language's preference order
    (`asr.primary`, set from the panel leaderboard), then to the lowest total CER. A plain
    medoid is not enough: with one broken model it picks between the two good ones by
    their distance to the broken one
  * otherwise the first sane model in the language's preference order (`asr.primary`);
    if that is not the first choice, the segment is capped at review
  * checker-only models (`asr.checker_only`) vote and count towards consensus, but their
    text is never chosen - e.g. a model whose licence would make anything trained on its
    output a derivative of it
  * model families (`asr.families`): models that agree too closely to be independent (on this
    corpus IndicConformer and Indic-Transcribe sit at a median phonetic distance of 0.0 in
    Kannada and Hindi, against 0.05-0.30 to every other model) count as ONE voter - a writer
    is never verified by its own family, and a family adds at most one jury vote
  * agreement is reported as a jury: how many independent model families match the chosen text

Each check is a veto (hard failure), a review trigger, or a feature for the decision score:
  decode stats      Whisper compression ratio / avg log-prob / no-speech (when Whisper is chosen)
  repetition        unique-word ratio, repeated trigrams, character runs, overlong words
  stock phrases     known hallucinations, vetoed only when the other model does not hear them
  script            letters in the language's script vs other scripts vs Latin (code-mixing)
  speaking rate     chars/second: absolute bounds + per-language robust z-score
  agreement         phonetic-key CER between the chosen text and the independent model(s),
                    anchored to a per-language null distribution of mismatched pairs
  verifier health   a verifier that looped or hit Whisper's 448-token limit is compared on
                    the part it covers (prefix match); one with no usable part is no evidence
  CTC alignment     MMS likelihood of the Whisper text (a model scoring another model's words)
  language          LID model agreement, CTC language vote, script of the verifier's output
"""
from __future__ import annotations

import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common import Stage
from ..langrescue import rescue as rescue_language
from ..textnorm import (cer, edge_overhang, key_cer, normalize, phonetic_key, prefix_cer, repetition_stats, script_profile,
                        trim_loop)


# languages one LID class can stand for: same spoken language, different script or dialect label
SAME_SPOKEN = {"hi": ("ur", "bho", "mai", "hne", "bgc"), "ur": ("hi",)}


class Validate(Stage):
    name = "validate"
    config_sections = ("validate", "text", "asr")
    upstream = "asr"
    code_deps = ("textnorm", "speakercheck", "langrescue")

    def run(self, rows):
        v = self.cfg["validate"]
        scripts = self.cfg["text"]["scripts"]
        primary_cfg = self.cfg["asr"].get("primary", {"default": ["whisper"]})
        checkers = set(self.cfg["asr"].get("checker_only") or [])
        fam_of = {m: f"family{i}" for i, group in enumerate(self.cfg["asr"].get("families") or []) for m in group}
        family = lambda m: fam_of.get(m, m)  # noqa: E731
        self.family = family
        phrases = load_phrases(self.cfg.root / v["hallucination_phrases"])
        live = [r for r in rows if not r["hard_fail"]]

        for r in live:
            hyps = {k: h for k, h in (r.get("hyps") or {}).items() if normalize(h.get("text", ""))}
            fails, review = [], []
            expected = scripts.get(r["lang"], "Latin")
            sane = {k: not self.hallucinated(h, phrases, expected) for k, h in hyps.items()}

            # ---- transcript of record
            pref = primary_cfg.get(r["lang"], primary_cfg["default"])
            pref = [pref] if isinstance(pref, str) else list(pref)
            order = [k for k in pref if k in hyps] + [k for k in hyps if k not in pref and k not in checkers]
            pool = [k for k in order if sane[k]]                       # writers that produced usable text
            voters = pool + [k for k in hyps if k in checkers and sane[k]]
            if len(voters) >= 3 and pool:
                keys = {k: phonetic_key(hyps[k]["text"]) for k in voters}
                match = lambda x, y: min(key_cer(keys[x], keys[y]), key_cer(keys[y], keys[x]))  # noqa: E731 (CER is asymmetric)
                support = {k: len({family(o) for o in voters if family(o) != family(k) and match(k, o) <= v["agreement"]["accept_cer"]})
                           for k in pool}
                chosen = min(pool, key=lambda k: (-support[k], order.index(k),
                                                  sum(cer(hyps[k]["text"], hyps[o]["text"]) for o in voters if o != k)))
                selection = "consensus"
            else:
                chosen = pool[0] if pool else (order[0] if order else None)
                selection = "primary" if chosen and order and chosen == order[0] else "fallback"
                if chosen and order and chosen != order[0]:
                    review.append("primary_model_failed")
            text = hyps[chosen]["text"] if chosen else ""
            stripped = text.lstrip()
            while stripped and unicodedata.category(stripped[0]) in ("Mn", "Mc", "Me"):
                stripped = stripped[1:]          # orphan vowel sign: the segment starts mid-word
            if stripped != text.lstrip():
                r["flags"].append("boundary_fragment")
            text = stripped.lstrip()
            r.update(text=text, text_normalized=normalize(text), text_source=chosen, text_selection=selection)
            if re.search(r"\d", text):
                # training text must be in spoken form; digits need a verbalizer or a human, and
                # the agreement metric cannot compare "1610" with its spoken words
                review.append("digits_need_verbalization")
            if not r["text_normalized"]:
                fails.append("empty_transcript")

            # ---- Whisper decode statistics, when Whisper's words are the ones kept
            w = (r.get("hyps") or {}).get("whisper", {})
            if chosen == "whisper":
                if w.get("compression_ratio", 0) > v["whisper"]["max_compression_ratio"]:
                    fails.append("whisper_repetition")
                if (w.get("no_speech_prob", 0) > v["whisper"]["max_no_speech_prob"]
                        and w.get("avg_logprob", 0) < v["whisper"]["min_avg_logprob"]):
                    fails.append("whisper_no_speech")
                elif w.get("avg_logprob", 0) < v["whisper"]["min_avg_logprob"]:
                    review.append("whisper_low_confidence")

            # ---- repetition / gibberish on the chosen text
            rep = repetition_stats(text)
            rc = v["repetition"]
            if rep["n_words"] >= 5 and rep["unique_ratio"] <= rc["min_unique_word_ratio"]:
                fails.append("repeated_words")
            if rep["max_trigram_repeats"] > rc["max_ngram_repeats"]:
                fails.append("repeated_ngrams")
            if rep["longest_word"] > rc["max_word_chars"] or rep["max_char_run"] >= 6 or rep["max_unit_repeats"] >= 6:
                fails.append("gibberish_token")

            # ---- script of the chosen text
            sp = script_profile(text, expected)
            if sp["letters"] and sp["wrong_share"] > 1 - v["min_script_purity"]:
                fails.append(f"wrong_script({sp['dominant']})")
            elif sp["latin_share"] > 0.3:
                review.append("code_mixed_latin")
            elif sp["latin_share"] > 0:
                r["flags"].append("contains_latin")

            # ---- speaking rate
            n_chars = len(r["text_normalized"].replace(" ", ""))
            speech_sec = max(0.3, r["duration"] * r.get("speech_ratio", 1.0))
            cps = n_chars / speech_sec
            cc = v["chars_per_sec"]
            if n_chars and cps > cc["max"]:
                fails.append("implausible_speaking_rate")       # more text than the audio can hold
            elif n_chars and cps < cc["min"]:
                if speech_sec >= cc.get("min_speech_sec", 2.0):
                    fails.append("implausible_speaking_rate")   # words missing from the transcript
                else:
                    r["flags"].append("short_filler")            # a drawn-out "haa" / "hmm"

            # ---- agreement with the independent model(s)
            ac = v["agreement"]
            others = {k: h["text"] for k, h in hyps.items() if k != chosen}
            cers = {k: round(cer(text, t), 4) for k, t in others.items()}       # native script, reported
            pcers, coverage, verifier_state = {}, {}, {}
            for k, t in others.items():
                h = hyps[k]
                state, part = "ok", t
                if h.get("truncated") or t.rstrip().endswith("\ufffd"):
                    state, part = "truncated", t.rstrip().rstrip("\ufffd")
                elif not sane[k]:
                    part = trim_loop(t)
                    state = "loop_trimmed" if len(part.split()) < len(t.split()) else "hallucinated"
                if state == "ok":
                    pcers[k], coverage[k] = round(key_cer(phonetic_key(text), phonetic_key(t)), 4), 1.0
                elif state in ("truncated", "loop_trimmed") and phonetic_key(part):
                    pcers[k], coverage[k] = prefix_cer(text, part)
                verifier_state[k] = state
            usable = {k: c for k, c in pcers.items() if coverage[k] >= ac["min_verified_fraction"] or c > ac["review_cer"]}
            usable = {k: c for k, c in usable.items() if family(k) != family(chosen)}   # never verified by its own family
            agree = min(usable.values()) if usable else None
            jury_votes = len({family(k) for k, c in usable.items() if c <= ac["accept_cer"]})  # independent families
            best_v = min(usable, key=usable.get) if usable else None
            if not others or all(family(k) == family(chosen) for k in others):
                review.append("single_model_only")
            elif agree is None and pcers:
                review.append("partially_verified")  # verifier agrees, but on too little of the segment
            elif agree is None:
                review.append("verifier_unusable")   # the cross-check model failed - no evidence either way
            if any(s != "ok" for s in verifier_state.values()):
                r["flags"].append("verifier_" + "_".join(sorted(set(s for s in verifier_state.values() if s != "ok"))))
            if normalize(text) in phrases and (agree is None or agree > ac["accept_cer"]):
                fails.append("stock_hallucination_phrase")  # "thank you" is real only if both hear it

            # ---- writer dropped opening/closing words that independent checkers heard
            et = v.get("edge_truncation") or {}
            edge = {}
            if et.get("enabled", True) and chosen:
                usable_chk = {k: t for k, t in others.items() if verifier_state.get(k) == "ok"}
                edge = detect_edge_truncation(text, usable_chk, speech_sec, et,
                                              lambda k: family(k) != family(chosen))
                if edge:
                    review.append("writer_edge_truncated")

            # ---- CTC: does the acoustic model support the words?
            chosen_h = (r.get("hyps") or {}).get(chosen, {}) if chosen else {}
            ctc_oov = chosen_h.get("ctc_oov")
            if ctc_oov is not None and ctc_oov > 0.3:
                fails.append("text_outside_acoustic_vocab")

            # ---- language consistency
            resolved = "lang_ctc_conf" in r and "lid_ctc_conflict" not in r["flags"]
            if not r.get("lang_models_agree", True):
                if resolved or any(f.startswith("lid_relabelled") for f in r["flags"]):
                    r["flags"].append("lid_resolved_by_ctc")   # 2 of 3 votes agree
                else:
                    review.append("lid_models_disagree")
            if "lid_uncertain" in r["flags"]:
                review.append("lid_uncertain")
            if "lid_ctc_conflict" in r["flags"]:
                review.append("lid_ctc_conflict")
            # a fourth, transcript-model language vote (Indic-Transcribe identifies the language from
            # its own encoder). Hindi and Urdu are one spoken language and its Hindi-belt dialect
            # classes absorb Hindi, so those count as agreeing.
            lid_checker = None
            top = ((r.get("hyps") or {}).get("indictranscribe") or {}).get("lid_top") or []
            if top:
                lid_checker = {"lang": top[0][0], "p": top[0][1]}
                same = {r["lang"], *SAME_SPOKEN.get(r["lang"], ())}
                if top[0][0] not in same and top[0][1] >= v.get("lid_checker_min_p", 0.9):
                    review.append("lid_checker_disagrees")
            conflicts = [k for k, t in others.items()
                         if script_profile(t, expected)["letters"] >= 5 and script_profile(t, expected)["wrong_share"] > 0.3]
            if conflicts and len(conflicts) == len(others):
                review.append("verifier_script_conflict")   # no model confirms the language's script
            elif conflicts:
                r["flags"].append("verifier_script_conflict_partial")

            r.update({
                "chars_per_sec": round(cps, 3),
                "script": sp,
                "repetition": rep,
                "cross_cer": cers,
                "agreement_cer": cers.get(best_v) if best_v else (min(cers.values()) if cers else None),
                "phonetic_cer": pcers,
                "agreement": agree,                       # decision metric: phonetic key CER
                "jury_votes": jury_votes,                  # other models within accept_cer of the chosen text
                "jury_size": len(hyps),                    # models that produced text
                "lid_checker": lid_checker,                # Indic-Transcribe's own language guess
                "verified_fraction": coverage.get(best_v) if best_v else None,
                "verifier_state": verifier_state,
                "ctc_score": chosen_h.get("ctc_score"),
                "ctc_oov": ctc_oov,
                "ctc_whisper": w.get("ctc_score") if verifier_state.get("whisper", "ok") == "ok" else None,
                "mms_frame_conf": (r.get("hyps") or {}).get("mms", {}).get("frame_conf"),
                "whisper_avg_logprob": w.get("avg_logprob"),
                "whisper_no_speech_prob": w.get("no_speech_prob"),
                "whisper_compression_ratio": w.get("compression_ratio"),
                "edge_truncated": edge or None,           # {"head"|"tail": {models, chars, sec}}
                "checks_failed": sorted(set(fails)),
                "review_reasons": sorted(set(review)),
            })

        # ---- recording-level language evidence can clear a language-only dispute (asrcurate/langrescue.py)
        self.lang_rescue = rescue_language(live, v.get("lang_rescue") or {}, SAME_SPOKEN)

        # ---- chance level of the agreement metric, per language: compare each segment's
        # transcript with the verifier texts of a *different* random segment, taking the
        # closest one - exactly as `agreement` takes the closest of the segment's own verifiers
        self.null = {}
        rng = random.Random(self.cfg["run"]["seed"])
        by_l = defaultdict(list)
        for r in live:
            src = r.get("text_source")
            vh = [h["text"] for k, h in (r.get("hyps") or {}).items()
                  if src and self.family(k) != self.family(src) and h.get("text") and (r.get("verifier_state") or {}).get(k) == "ok"]
            if r.get("text") and vh:
                by_l[r["lang"]].append((phonetic_key(r["text"]), [phonetic_key(t) for t in vh]))
        for lang, pairs in by_l.items():
            if len(pairs) < 20:
                continue
            perm = list(range(len(pairs)))
            rng.shuffle(perm)
            null = np.array([min(key_cer(pairs[i][0], o) for o in pairs[j][1]) for i, j in enumerate(perm) if i != j])
            self.null[lang] = {"n": int(len(null)), "p01": round(float(np.percentile(null, 1)), 3),
                               "p05": round(float(np.percentile(null, 5)), 3), "p50": round(float(np.median(null)), 3)}
            for r in live:
                if r["lang"] == lang and r.get("agreement") is not None:
                    r["agreement_chance_p"] = round(float(np.mean(null <= r["agreement"])), 4)

        # ---- per-language robust speaking-rate outliers (needs the whole corpus)
        by_lang = defaultdict(list)
        for r in live:
            if not r["checks_failed"]:
                by_lang[r["lang"]].append(r["chars_per_sec"])
        for r in live:
            xs = by_lang.get(r["lang"], [])
            if len(xs) >= 20:
                med = float(np.median(xs))
                mad = float(np.median(np.abs(np.array(xs) - med))) * 1.4826 or 1.0
                z = (r["chars_per_sec"] - med) / mad
                r["cps_robust_z"] = round(z, 2)
                if abs(z) > v["chars_per_sec"]["robust_z"] and not r["checks_failed"]:
                    r["review_reasons"].append("speaking_rate_outlier")

        # ---- a second opinion on who is speaking (Sortformer), for segments cut from mono calls
        sc = v.get("speaker_check") or {}
        self.speaker_stats = {}
        if sc.get("enabled") and self.speaker_dir().is_dir():
            from ..speakercheck import check
            self.speaker_stats = check([r for r in live if not r["checks_failed"]], self.speaker_dir(), sc)
        return rows

    def speaker_dir(self):
        return self.cfg.root / ((self.cfg["validate"].get("speaker_check") or {}).get("source") or "-")

    def fingerprint(self) -> dict:
        """The Sortformer RTTMs are an input too: new ones re-run the stage."""
        from ..speakercheck import source_hash
        fp = super().fingerprint()
        fp["speaker_check_hash"] = source_hash(self.speaker_dir())
        return fp

    def extra_meta(self):
        return {"agreement_null": getattr(self, "null", {}), "speaker_check": getattr(self, "speaker_stats", {}),
                "lang_rescue": getattr(self, "lang_rescue", {})}

    def hallucinated(self, h, phrases, expected) -> bool:
        v = self.cfg["validate"]
        t = h.get("text", "")
        rep = repetition_stats(t)
        sp = script_profile(t, expected)
        return (h.get("compression_ratio", 0) > v["whisper"]["max_compression_ratio"]
                or (rep["n_words"] >= 5 and rep["unique_ratio"] <= v["repetition"]["min_unique_word_ratio"])
                or rep["max_trigram_repeats"] > v["repetition"]["max_ngram_repeats"]
                or rep["max_char_run"] >= 6 or rep["max_unit_repeats"] >= 6
                or (sp["letters"] > 0 and sp["wrong_share"] > 1 - v["min_script_purity"]))


def detect_edge_truncation(text: str, checkers: dict, speech_sec: float, et: dict, independent) -> dict:
    """The writer's text starts (ends) later (earlier) than what the checkers heard.

    `checkers` maps model -> text of every usable cross-check hypothesis (Indic-Transcribe counts:
    it is the writer's family, but it decodes differently enough to hear opening words the writer
    drops). A side is flagged when >= `min_models` of them carry >= `min_chars` phonetic-key
    characters (and >= `min_sec` seconds at the writer's own speaking rate) outside the matched
    stretch, each matching the writer well inside it (`max_core_cer`), and at least one of them is
    independent of the writer (`independent(model) -> bool`)."""
    wkey = phonetic_key(text)
    if len(wkey) < 20:
        return {}
    kps = max(len(wkey) / max(speech_sec, 0.3), 1e-6)
    votes = {"head": [], "tail": []}
    for k, t in checkers.items():
        ckey = phonetic_key(t)
        if len(ckey) < len(wkey) + 3:        # cheap necessary condition: it must hold more than the writer
            continue
        o = edge_overhang(wkey, ckey, et.get("margin", 0.5))
        if not o or o["core"] > et.get("max_core_cer", 0.4):
            continue
        for side, bucket in votes.items():
            if o[side] >= et.get("min_chars", 6) and o[side] / kps >= et.get("min_sec", 0.6):
                bucket.append((k, o[side]))
    out = {}
    for side, vs in votes.items():
        if len(vs) >= et.get("min_models", 2) and any(independent(k) for k, _ in vs):
            n = min(c for _, c in vs)
            out[side] = {"models": sorted(k for k, _ in vs), "chars": n, "sec": round(n / kps, 2)}
    return out


def load_phrases(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {normalize(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")}
