"""Recover segments whose only problem is an uncertain language label (corpus-level pass, run by validate).

Most recordings are monolingual, so the strongest language evidence is the recording itself: the language
of its *clean* segments (all LID models agree, high confidence, nothing else wrong). A disputed segment
is then either
  * confirmed - its label equals the recording's language and Indic-Transcribe's own LID agrees with both
    (an independent text-side vote): the lid_* review reasons are dropped (flag `lid_rescued_by_recording`)
    and decide scores the segment as usual; or
  * a relabel candidate - label differs from the recording's language and the checker sides with the
    recording: `lang_suggested` is set and the reason `lid_relabel_candidate` added. Its transcripts are in
    the wrong language, so it must be re-transcribed with the suggested language (tools/reasr.py), not accepted.
Anything else keeps its original reasons. Segments with any non-language problem are never touched.
"""
from __future__ import annotations

from collections import Counter, defaultdict

LID_REASONS = {"lid_models_disagree", "lid_ctc_conflict", "lid_uncertain", "lid_checker_disagrees"}


def same(a, b, same_spoken):
    return a == b or b in same_spoken.get(a, ()) or a in same_spoken.get(b, ())


def rescue(rows, cfg, same_spoken):
    c = cfg
    if not c.get("enabled", False):
        return {}
    clean = defaultdict(Counter)
    for r in rows:
        if r.get("source_id") is None or r.get("lang") is None:
            continue
        if (not r.get("hard_fail") and not r.get("checks_failed") and r.get("lang_models_agree")
                and (r.get("lang_conf") or 0) >= c["clean_min_conf"] and (r.get("duration") or 0) >= c["clean_min_sec"]
                and not any(f.startswith("lid_") for f in r.get("flags") or [])
                and not (set(r.get("review_reasons") or []) & LID_REASONS)):
            clean[r["source_id"]][r["lang"]] += r["duration"]
    n = Counter()
    for r in rows:
        rr = set(r.get("review_reasons") or [])
        lid = rr & LID_REASONS
        if r.get("hard_fail") or r.get("checks_failed") or not lid or (rr - LID_REASONS) or r.get("lang") is None:
            continue
        cnt = clean.get(r.get("source_id"))
        tot = sum(cnt.values()) if cnt else 0
        if tot < c["min_source_sec"]:
            n["no_source_prior"] += 1
            continue
        s, v = cnt.most_common(1)[0]
        ck = r.get("lid_checker") or {}
        if v / tot < c["min_source_share"] or not ck.get("lang") or (ck.get("p") or 0) < c["checker_min_p"]:
            n["weak_evidence"] += 1
            continue
        L = r["lang"]
        a = r.get("agreement")
        if same(L, s, same_spoken) and same(ck["lang"], L, same_spoken):
            if a is not None and a <= c["max_agreement_cer"]:
                r["review_reasons"] = sorted(rr - LID_REASONS)
                r.setdefault("flags", []).append("lid_rescued_by_recording")
                n["confirmed"] += 1
            else:
                n["confirm_but_transcript_weak"] += 1
        elif not same(L, s, same_spoken) and same(ck["lang"], s, same_spoken):
            r["lang_suggested"] = s
            r["review_reasons"] = sorted((rr - LID_REASONS) | {"lid_relabel_candidate"})
            n["relabel_candidate"] += 1
        else:
            n["unresolved"] += 1
    return dict(n)
