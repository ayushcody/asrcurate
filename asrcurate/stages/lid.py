"""Stage 3 — spoken language identification.

Short utterances are where acoustic LID breaks, so three things are combined:
  1. two independent acoustic models (MMS-LID-256 and VoxLingua107-ECAPA), each
     restricted to the candidate languages and renormalized, fused log-linearly;
  2. a speaker-level prior: inside a recording, the duration-weighted posterior of the
     speaker's longer (>= 3 s) segments, so a 1.5 s turn inherits its speaker's language
     unless its own evidence is strong;
  3. later, in `validate`, the script of the transcript is checked against the label.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..common import Stage, load_audio, log, pick_device
from ..textnorm import ISO3, ISO3_ALT

EPS = 1e-6


class LanguageID(Stage):
    name = "lid"
    config_sections = ("lid",)
    upstream = "quality"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.device = pick_device(cfg["run"]["device"])
        self.langs = list(cfg["lid"]["languages"])

    def run(self, rows):
        live = [r for r in rows if not r["hard_fail"]]
        work = self.cfg.p("work_dir")
        audio = {r["segment_id"]: load_audio(work / r["audio_path"], start=r["start"], end=r["end"]) for r in live}
        per_model = {}
        for key, spec in self.cfg["lid"]["models"].items():
            fn = {"mms": self.mms, "voxlingua": self.voxlingua}[key]
            try:
                per_model[key] = (fn(spec["name"], live, audio), spec["weight"])
            except Exception as e:  # missing / gated / corrupt weights: degrade, do not abort the corpus
                log.error("lid: model %s unavailable (%s: %s) - continuing without it", key, type(e).__name__, str(e)[:160])
                continue
            log.info("lid: %s scored %d segments", key, len(live))
        if live and not per_model:
            raise RuntimeError("lid: no LID model could be loaded")

        # fuse: sum of weighted log-probs over the candidate set
        fused = {}
        for r in live:
            sid = r["segment_id"]
            logit = np.zeros(len(self.langs))
            for key, (scores, w) in per_model.items():
                logit += w * np.log(scores[sid] + EPS)
            fused[sid] = softmax(logit)

        # speaker prior from the speaker's longer segments in the same recording
        pc = self.cfg["lid"]["prior"]
        prior = {}
        if pc["weight"] > 0:
            acc = defaultdict(lambda: np.zeros(len(self.langs)))
            for r in live:
                if r["kind"] != "clip" and r["duration"] >= pc["min_sec_for_prior"]:
                    acc[r["speaker_local"]] += r["duration"] * fused[r["segment_id"]]
            prior = {k: v / v.sum() for k, v in acc.items() if v.sum() > 0}

        for r in rows:
            if r["hard_fail"]:
                continue
            sid = r["segment_id"]
            post = fused[sid]
            pr = prior.get(r["speaker_local"])
            final = softmax(np.log(post + EPS) + pc["weight"] * np.log(pr + EPS)) if pr is not None else post
            order = np.argsort(-final)
            top = [(self.langs[i], round(float(final[i]), 4)) for i in order[:3]]
            model_top = {k: self.langs[int(np.argmax(s[sid]))] for k, (s, _) in per_model.items()}
            r.update({
                "lang": top[0][0],
                "lang_conf": top[0][1],
                "lang_margin": round(top[0][1] - top[1][1], 4),
                "lang_top3": top,
                "lang_acoustic": self.langs[int(np.argmax(post))],
                "lang_acoustic_conf": round(float(post.max()), 4),
                "lang_prior": None if pr is None else self.langs[int(np.argmax(pr))],
                "lang_by_model": model_top,
                "lang_models_agree": len(set(model_top.values())) == 1,
            })
            if top[0][1] < self.cfg["lid"]["min_confidence"]:
                r["flags"].append("lid_uncertain")
            if pr is not None and r["lang_acoustic"] != r["lang"]:
                r["flags"].append("lid_from_prior")
        return rows

    # ------------------------------------------------------------------ models
    def mms(self, name, live, audio):
        import torch
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

        fe = AutoFeatureExtractor.from_pretrained(name)
        model = Wav2Vec2ForSequenceClassification.from_pretrained(name).to(self.device).eval()
        if self.device == "cuda":
            model = model.half()
        labels = model.config.id2label
        col = {}  # candidate index -> model label index
        for idx, lab in labels.items():
            iso1 = next((k for k, v in ISO3.items() if v == lab), ISO3_ALT.get(lab))
            if iso1 in self.langs and self.langs.index(iso1) not in col:
                col[self.langs.index(iso1)] = int(idx)
        out = {}
        order = sorted(live, key=lambda r: r["duration"])
        bs = 16 if self.device == "cuda" else 4
        for i in range(0, len(order), bs):
            batch = order[i:i + bs]
            feats = fe([audio[r["segment_id"]] for r in batch], sampling_rate=16000, return_tensors="pt",
                       padding=True, return_attention_mask=True)
            x = feats["input_values"].to(self.device)
            if self.device == "cuda":
                x = x.half()
            with torch.no_grad():
                logits = model(x, attention_mask=feats["attention_mask"].to(self.device)).logits.float()
            lp = torch.log_softmax(logits, -1).cpu().numpy()
            for r, row in zip(batch, lp):
                out[r["segment_id"]] = restrict(row, col, len(self.langs))
        return out

    def voxlingua(self, name, live, audio):
        import torch
        from speechbrain.inference.classifiers import EncoderClassifier

        dev = "cuda" if self.device == "cuda" else "cpu"
        clf = EncoderClassifier.from_hparams(source=name, run_opts={"device": dev})
        enc = clf.hparams.label_encoder
        col = {}
        for idx in range(len(enc.ind2lab)):
            iso1 = enc.ind2lab[idx].split(":")[0].strip()
            if iso1 in self.langs:
                col[self.langs.index(iso1)] = idx
        out = {}
        order = sorted(live, key=lambda r: r["duration"])
        for i in range(0, len(order), 16):
            batch = order[i:i + 16]
            n = max(len(audio[r["segment_id"]]) for r in batch)
            x = torch.zeros(len(batch), n)
            lens = torch.zeros(len(batch))
            for j, r in enumerate(batch):
                a = audio[r["segment_id"]]
                x[j, :len(a)] = torch.from_numpy(a)
                lens[j] = len(a) / n
            with torch.no_grad():
                lp = clf.classify_batch(x.to(dev), lens.to(dev))[0].cpu().numpy()  # log-probs
            for r, row in zip(batch, lp):
                out[r["segment_id"]] = restrict(row, col, len(self.langs))
        return out


def restrict(logprobs: np.ndarray, col: dict[int, int], n: int) -> np.ndarray:
    """Probabilities over the candidate set. Languages a model does not know get the
    smallest probability it gave any supported candidate (it can neither vote for nor
    veto them)."""
    p = np.full(n, np.nan)
    for ci, mi in col.items():
        p[ci] = np.exp(logprobs[mi])
    known = p[~np.isnan(p)]
    floor = known.min() if len(known) else 1.0 / n
    p = np.where(np.isnan(p), floor, p)
    return p / p.sum()


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()
