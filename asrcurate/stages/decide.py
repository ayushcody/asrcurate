"""Stage 6 — decision: hard vetoes, then one calibrated score, then three bands.

How disagreeing signals are resolved:
  1. A veto beats any score. Hard failures from segmentation/quality and failed
     validation checks reject the segment whatever its confidence.
  2. Soft signals are combined into one score with a logistic model, never stacked
     if-statements. Out of the box it uses the prior weights below; `tools/calibrate.py`
     refits them on a hand-checked gold set and writes `calibration_model`.
  3. Review triggers (disagreeing LID models, single-model transcripts, code-mixed
     Latin, speaking-rate outliers...) cap a segment at `review`: they never reject on
     their own and never let it through unseen.
  4. Agreement must also beat chance: two models both writing a one-word backchannel agree
     by chance as often as by hearing it, so accepted agreement has to beat 99% of
     mismatched pairs in its language (`max_chance_p`).
  5. Precision over recall: thousands of hours make dropped data cheap and wrong labels
     expensive, so the accept band is narrow and everything uncertain goes to a human.
  6. A person has the last word. Decisions saved from the review pages (JSON files in
     `human_labels_dir`) override the machine: approved -> accepted with the person's text
     and language, wrong / not speech -> rejected. The machine's own decision is kept in
     `machine_status` / `machine_reasons`, so the audit trail shows both.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter

import numpy as np

from ..common import Stage, log
from ..textnorm import clean, normalize

APPROVE = {"correct", "minor"}
REJECT = {"wrong", "not_speech", "wrong_language"}


def load_human_labels(folder) -> dict:
    """{segment_id: label} from every *.json in folder (later files win). Each file is what the
    review pages download: {"labels": {segment_id: {"verdict", "corrected"?, "lang"?, "t"?}}}."""
    out = {}
    if folder is None or not folder.is_dir():
        return out
    for f in sorted(folder.glob("*.json")):
        for sid, lab in json.loads(f.read_text(encoding="utf-8")).get("labels", {}).items():
            if lab.get("verdict") and lab["verdict"] != "cant_judge":
                if sid not in out or lab.get("t", 0) >= out[sid].get("t", 0):
                    out[sid] = lab
    return out


def apply_human(r: dict, lab: dict) -> bool:
    """Apply one person's decision to a decided row; returns False when it cannot be applied."""
    v = lab["verdict"]
    text = clean(lab["corrected"]) if (lab.get("corrected") or "").strip() else r.get("text")
    if v not in APPROVE | REJECT or (v in APPROVE and not (text and normalize(text))):
        return False                                       # nothing to accept: no transcript at all
    r["machine_status"], r["machine_reasons"] = r["status"], list(r.get("decision_reasons") or [])
    if v in APPROVE:
        reasons = ["human_approved"] + (["human_corrected"] if text != r.get("text") else [])
        if lab.get("lang") and lab["lang"] != r.get("lang"):
            reasons.append(f"human_lang_{r.get('lang')}_to_{lab['lang']}")
            r["lang"] = lab["lang"]
        r.update(status="accepted", text=text, text_normalized=normalize(text), decision_reasons=reasons)
    else:
        r.update(status="rejected", decision_reasons=[f"human_{v}"])
    r["human_verified"], r["human_verdict"] = True, v
    r.pop("review_priority", None)
    return True

FEATURES = ["agree", "agree_missing", "jury", "ctc_whisper", "mms_conf", "whisper_lp", "lid_conf", "dnsmos", "snr",
            "short"]

# Prior weights, set by hand before any labels exist, from published thresholds (Whisper
# logprob -1.0, DNSMOS 3.0) and this corpus' measured distributions: the agreement metric
# (phonetic-key CER) is ~0.07-0.28 for pairs that heard the same words and >= 0.6 for
# mismatched pairs; Whisper text that matches the audio scores about -1 nats/char under
# MMS CTC, hallucinated text below -4. Each feature is scaled so 0 is neutral and +/-1 a
# clear move either way; `tools/calibrate.py` replaces these with fitted weights. `jury`
# rewards a second and third independent model matching the transcript (0 when only one does).
PRIOR = {"intercept": -0.3, "coef": {"agree": 1.8, "agree_missing": -1.0, "jury": 0.4, "ctc_whisper": 0.6, "mms_conf": 0.6,
                                     "whisper_lp": 0.3, "lid_conf": 0.5, "dnsmos": 0.35, "snr": 0.25,
                                     "short": -0.3}}


# review triggers that also make the score itself unreliable, so a low score must not
# reject: "1610" vs its spoken words looks like disagreement to every text comparison
FORCE_REVIEW = {"digits_need_verbalization", "lid_relabel_candidate"}   # relabel: the text is in the wrong language, the score says nothing


def features(r: dict) -> dict:
    a = r.get("agreement")
    ctc = r.get("ctc_whisper")
    conf = r.get("mms_frame_conf")
    lp = r.get("whisper_avg_logprob")
    clip = lambda x, lo, hi: float(min(hi, max(lo, x)))  # noqa: E731
    return {
        "agree": 0.0 if a is None else clip((0.30 - a) / 0.12, -3, 2),
        "agree_missing": 1.0 if a is None else 0.0,
        "jury": clip(r.get("jury_votes", 0) - 1, 0, 2),
        "ctc_whisper": 0.0 if ctc is None else clip((ctc + 2.0) / 1.0, -2, 1.5),
        "mms_conf": 0.0 if conf is None else clip((conf - 0.8) / 0.1, -2, 1.5),
        "whisper_lp": 0.0 if lp is None else clip((lp + 0.7) / 0.4, -2, 1.5),
        "lid_conf": clip((r.get("lang_conf", 0.6) - 0.6) / 0.2, -2, 2),
        "dnsmos": clip((r.get("dnsmos_ovrl", 2.5) - 2.5) / 0.5, -2, 2),
        "snr": clip((r.get("snr_db", 10) - 10) / 10, -1.5, 1.5),
        "short": 1.0 if r["duration"] < 3.0 else 0.0,
    }


def score(r: dict, model: dict) -> float:
    f = features(r)
    z = model["intercept"] + sum(model["coef"].get(k, 0.0) * f[k] for k in FEATURES)
    return 1 / (1 + math.exp(-z))


class Decide(Stage):
    name = "decide"
    config_sections = ("decide", "validate")
    upstream = "validate"

    def run(self, rows):
        d = self.cfg["decide"]
        model, acc_t, rev_t = PRIOR, d["accept_score"], d["review_score"]
        self.model_name = "prior"
        if d.get("calibration_model"):
            cal = json.loads((self.cfg.root / d["calibration_model"]).read_text())
            model, acc_t, rev_t = cal["model"], cal["accept_score"], cal["review_score"]
            self.model_name = d["calibration_model"]
        acc_cer = self.cfg["validate"]["agreement"]["accept_cer"]
        max_p = d.get("max_chance_p", 1.0)
        for r in rows:
            if r["hard_fail"]:
                r.update(status="rejected", decision_reasons=[r["hard_fail"]], quality_score=0.0)
                continue
            if r.get("checks_failed"):
                r.update(status="rejected", decision_reasons=list(r["checks_failed"]), quality_score=0.0)
                continue
            s = score(r, model)
            reasons = list(r.get("review_reasons", []))
            agree = r.get("agreement")
            chance = r.get("agreement_chance_p")
            if s >= acc_t and not reasons and agree is not None and agree <= acc_cer and chance is not None and chance > max_p:
                status, reasons = "review", ["agreement_near_chance"]  # e.g. two models agreeing on "yes"
            elif s >= acc_t and not reasons and agree is not None and agree <= acc_cer:
                status = "accepted"
            elif s >= rev_t:
                status = "review"
                if not reasons:
                    reasons = ["score_in_review_band" if s < acc_t else "agreement_above_accept_threshold"]
            else:
                status, reasons = "rejected", ["low_confidence_score"] + reasons
            if status == "rejected" and FORCE_REVIEW & set(reasons):
                # the score is not valid evidence for these segments (see FORCE_REVIEW)
                status, reasons = "review", [x for x in reasons if x != "low_confidence_score"]
            r.update(status=status, decision_reasons=reasons, quality_score=round(s, 4))
            # review priority: most informative first = closest to the accept boundary
            if status == "review":
                r["review_priority"] = round(1 - abs(s - acc_t), 4)
        labels = load_human_labels(self.human_dir())
        self.n_human = 0
        if labels:
            moved = Counter()
            for r in rows:
                lab = labels.get(r["segment_id"])
                if lab and apply_human(r, lab):
                    self.n_human += 1
                    moved[(r["machine_status"], r["status"])] += 1
            log.info("human decisions applied to %d segments: %s", self.n_human,
                     {f"{a}->{b}": n for (a, b), n in moved.items()})
        assign_tiers(rows, self.cfg["decide"].get("tiers") or {})
        return rows

    def human_dir(self):
        d = self.cfg["decide"].get("human_labels_dir")
        return (self.cfg.root / d) if d else None

    def fingerprint(self) -> dict:
        """The human labels are an input too: a new or edited label file re-runs the stage."""
        fp = super().fingerprint()
        d, h = self.human_dir(), hashlib.sha1()
        if d and d.is_dir():
            for f in sorted(d.glob("*.json")):
                h.update(f.name.encode()); h.update(f.read_bytes())
        fp["human_labels_hash"] = h.hexdigest()[:12]
        return fp

    def extra_meta(self):
        return {"score_model": getattr(self, "model_name", "prior"), "human_decisions": getattr(self, "n_human", 0)}


def assign_tiers(rows, bands):
    """Grade accepted segments by how closely an independent model wrote the same text.

    `bands` maps tier -> highest native-script `agreement_cer` it admits, in increasing order
    (e.g. gold: 0.10, silver: 0.30); anything above the last band is "bronze". The bands come
    from experiments/calibration.py, where agreement_cer is measured against the writer's true
    WER on FLEURS mixed with noise from these calls, so each tier carries an expected error
    rate. `bands["by_lang"]` overrides them for a language whose writer is clearly worse at the
    same agreement (Tamil: ~26% WER even when the models agree, so it gets no gold).
    Human-confirmed segments are their own tier. Every tier is accepted: the tier lets a
    trainer weight or filter the data, it does not change the accept decision."""
    by_lang = bands.get("by_lang") or {}
    default = {t: hi for t, hi in bands.items() if t != "by_lang"}
    orders = {}
    for r in rows:
        if r.get("status") != "accepted":
            r["tier"] = None
        elif r.get("human_verified"):
            r["tier"] = "human"
        else:
            lang = r.get("lang")
            if lang not in orders:
                b = by_lang.get(lang, default)
                orders[lang] = sorted(((t, hi) for t, hi in b.items() if hi is not None), key=lambda kv: kv[1])
            a = r.get("agreement_cer")
            r["tier"] = next((t for t, hi in orders[lang] if a is not None and a <= hi), "bronze")