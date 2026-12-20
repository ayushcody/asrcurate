"""Stage 4 — language resolution, transcription by independent models, CTC scoring.

Models: a per-language panel (`asr.models`), each model run only on languages it supports
  mms             Meta MMS-1B-all: CTC, one adapter per language (1,162 languages), native
                  script. Also the acoustic referee: every hypothesis is scored under its
                  CTC posteriors.
  whisper         Whisper large-v3 (faster-whisper/CTranslate2 on CUDA, batched beam search;
                  MLX greedy on Apple silicon). 99 languages; strongest on English.
  indicconformer  AI4Bharat IndicConformer-600M (hybrid CTC/RNNT, ONNX), trained on Indian
                  conversational speech; all 22 scheduled languages, including the five that
                  MMS has no adapter for.
  qwen            Qwen3-ASR-1.7B (LLM decoder). Strong on Hindi and English, the only
                  Indian language it supports - so it votes on Hindi and English only.
  indictranscribe Bodhan AI Indic-Transcribe-core (Canary: FastConformer encoder +
                  Transformer decoder, 1.2B). 22 scheduled languages + English. Its licence
                  makes any model "trained substantially on" its output a Derivative, so it
                  is a checker only (`asr.primary` never lists it) - its text is never exported.
  Different architectures (CTC, encoder-decoder, transducer, LLM) and training data make
  errors that are largely independent, which is what makes their agreement evidence.

Steps
  A. language resolution: for segments whose LID is not unanimous, run MMS with each
     candidate adapter. The adapter of the spoken language decodes with much higher
     confidence; that is a third, text-aware LID vote. Two votes out of three relabel.
  B. MMS transcription (log-posteriors kept on the CPU), then MMS is freed.
  C. the other panel models, one at a time on the GPU, each with a resumable per-model
     hypothesis cache (segment, language, model signature): adding a model to the panel
     or re-running the stage never re-decodes what an unchanged model already produced.
  D. CTC scoring: every hypothesis gets the per-character log-likelihood of its text
     under the MMS posteriors (forced alignment via CTC loss).
  E. escalation (`asr.escalation`): the slow checkers (Whisper, Qwen) are deferred on the
     languages they serve least. After the cheap tier, validate + decide run on a copy of the
     rows; a segment the cheap tier accepts with a clear margin (score >= accept + margin,
     duration >= min_duration) is settled, and only the rest are decoded by the deferred
     models. Measured on this corpus (experiments/ablation): the same decisions as the full
     panel on every segment, for 60% less decode time.
"""
from __future__ import annotations

import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common import Stage, load_audio, log, pick_device
from ..textnorm import ISO3, WHISPER_LANGS, clean, normalize


# MMS-1B-all adapter ids where they differ from the plain ISO 639-3 code. Languages with
# no adapter (Sanskrit, Kashmiri, Konkani, Manipuri, Bodo) get no CTC transcript or score
# and fall to `single_model_only` review - the gap is reported, not hidden.
MMS_ADAPTER = {"urd": "urd-script_arabic"}

# languages each model can transcribe (our ISO 639-1 labels)
INDICCONFORMER_LANGS = {"as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne",
                        "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"}
INDICTRANSCRIBE_LANGS = {"as", "bn", "brx", "doi", "en", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr",
                         "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"}
PANEL = ("mms", "whisper", "indicconformer", "qwen", "indictranscribe")


def panel_for(cfg, lang: str) -> list[str]:
    """Models that vote on `lang`: the configured list, minus models that cannot do the language."""
    ac = cfg["asr"]
    want = (ac.get("models") or {}).get(lang) or (ac.get("models") or {}).get("default") or ["mms", "whisper"]
    ok = {"mms": lang in ISO3, "whisper": lang in WHISPER_LANGS,
          "indicconformer": lang in INDICCONFORMER_LANGS and bool(ac.get("indicconformer")),
          "qwen": lang in ((ac.get("qwen") or {}).get("languages") or {}),
          "indictranscribe": lang in INDICTRANSCRIBE_LANGS and bool(ac.get("indictranscribe"))}
    return [m for m in want if ok.get(m)]


def whisper_backend(cfg, device: str) -> str:
    """faster-whisper (CTranslate2, beam search) on CUDA, MLX (greedy) on Apple silicon; `asr.whisper.backend`
    pins one, e.g. so a Mac run reuses hypotheses a GPU decoded (cached by this exact signature)."""
    b = cfg["asr"]["whisper"].get("backend", "auto")
    return b if b != "auto" else ("faster-whisper" if device == "cuda" else "mlx")


def split_at_pauses(wav, sr: int = 16000, max_s: float = 12.0, min_s: float = 3.0, frame_s: float = 0.02):
    """Cut a long waveform at the quietest 20 ms frame of each window so no piece is longer
    than max_s (and none but the last shorter than min_s)."""
    out, start, n, f = [], 0, len(wav), int(frame_s * sr)
    while n - start > max_s * sr:
        lo, hi = start + int(min_s * sr), start + int(max_s * sr)
        win = wav[lo:hi]
        k = len(win) // f
        rms = np.sqrt((win[: k * f].reshape(k, f) ** 2).mean(1) + 1e-12)
        cut = lo + int(np.argmin(rms)) * f + f // 2
        out.append(wav[start:cut])
        start = cut
    out.append(wav[start:])
    return out


def model_signature(cfg, name: str, device: str) -> str:
    """What determines a model's output: a cached hypothesis is reused only if this matches."""
    ac = cfg["asr"]
    if name == "whisper":
        wc = ac["whisper"]
        return (f"faster-whisper/{wc['model']} beam={wc['beam_size']} {wc['compute_type']}"
                if whisper_backend(cfg, device) == "faster-whisper" else f"mlx/whisper-{wc['model']} greedy")
    if name == "indicconformer":
        c = ac["indicconformer"]
        lf = c.get("long_form") or {}
        tail = f" long>{lf['max_piece_s']}s<{lf['keep_whole_ratio']}" if lf else ""
        return f"{c['model']}@{c['revision'][:8]} {c['decoding']}{tail}"
    if name == "qwen":
        c = ac["qwen"]
        return f"{c['model']}@{c['revision'][:8]} {c.get('dtype', 'float16')}"
    if name == "indictranscribe":
        c = ac["indictranscribe"]
        return f"{c['model']}@{c['revision'][:8]} {c.get('mode', 'native')} greedy"
    raise KeyError(name)


class HypCache:
    """Append-only JSONL per model: {"key": "segment|lang|signature", "hyp": {...}}."""

    def __init__(self, root: Path, name: str, sig: str):
        self.path, self.sig = root / f"{name}.jsonl", sig
        self.data = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                e = json.loads(line)
                self.data[e["key"]] = e["hyp"]

    def key(self, r):
        return f"{r['segment_id']}|{r['lang']}|{self.sig}"

    def get(self, r):
        return self.data.get(self.key(r))

    def put(self, rows, name):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for r in rows:
                h = r["hyps"].get(name)
                if h is not None:
                    self.data[self.key(r)] = h
                    f.write(json.dumps({"key": self.key(r), "hyp": h}, ensure_ascii=False) + "\n")


def compression_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b)) if b else 0.0


class Transcribe(Stage):
    name = "asr"
    config_sections = ("asr", "lid", "validate", "decide")   # escalation runs validate + decide on a copy
    upstream = "lid"
    code_deps = ("stages.validate", "stages.decide", "speakercheck", "textnorm")

    def __init__(self, cfg):
        super().__init__(cfg)
        self.device = pick_device(cfg["run"]["device"])
        self.models_used = {}
        self.panel_stats = {}
        self._mms = None
        self.escalation_stats = None

    def extra_meta(self):
        return {"models": self.models_used, "device": self.device, "panel": self.panel_stats,
                "escalation": self.escalation_stats}

    def run(self, rows):
        live = [r for r in rows if not r["hard_fail"]]
        work = self.cfg.p("work_dir")
        audio = {r["segment_id"]: load_audio(work / r["audio_path"], start=r["start"], end=r["end"]) for r in live}
        for r in live:
            r["hyps"] = {}
        # MMS first (language resolution + transcription), keeping its frame log-posteriors
        # on the CPU; then free it so each other model gets the whole GPU in turn; then score
        # every hypothesis against the stored posteriors. No segment is decoded by MMS twice.
        self.lp_cache = {}
        self.resolve_language(live, audio)
        for r in live:
            r["asr_panel"] = panel_for(self.cfg, r["lang"])
        self.mms_transcribe(live, audio)
        self.free_mms()
        runners = {"whisper": self.whisper, "indicconformer": self.indicconformer, "qwen": self.qwen,
                   "indictranscribe": self.indictranscribe}
        esc = self.cfg["asr"].get("escalation") or {}
        deferred = set(esc.get("models") or []) if esc.get("enabled") else set()
        skip = set(esc.get("skip_langs") or [])
        later = lambda r, m: m in deferred and r["lang"] not in skip  # noqa: E731
        for name in PANEL[1:]:
            todo = [r for r in live if name in r["asr_panel"] and not later(r, name)]
            if todo:
                self.run_cached(name, todo, audio, runners[name])
        if deferred:
            self.score_all(live, keep=True)
            hard = self.unresolved(rows, live, esc, later)
            for r in live:
                r["asr_tier"] = 2 if r["segment_id"] in hard else 1
                if r["segment_id"] not in hard:
                    r["asr_panel"] = [m for m in r["asr_panel"] if not later(r, m)]
            for name in PANEL[1:]:
                todo = [r for r in live if r["segment_id"] in hard and name in r["asr_panel"] and later(r, name)]
                if todo:
                    self.run_cached(name, todo, audio, runners[name])
            could = [r for r in live if any(later(r, m) for m in panel_for(self.cfg, r["lang"]))]
            self.escalation_stats = {
                "deferred_models": sorted(deferred), "eligible_segments": len(could),
                "eligible_hours": round(sum(r["duration"] for r in could) / 3600, 3),
                "escalated_segments": len(hard), "escalated_hours": round(sum(r["duration"] for r in live if r["segment_id"] in hard) / 3600, 3)}
            log.info("escalation: %d of %d segments (%.2f of %.2f h) needed the deferred models %s",
                     len(hard), len(could), self.escalation_stats["escalated_hours"],
                     self.escalation_stats["eligible_hours"], sorted(deferred))
        self.repair_edge_truncation(live, audio)
        self.score_all(live)
        stats = defaultdict(lambda: defaultdict(int))
        for r in live:
            for m in r["hyps"]:
                stats[r["lang"]][m] += 1
        self.panel_stats = {l: dict(v) for l, v in sorted(stats.items())}
        log.info("panel coverage (segments per model): %s", self.panel_stats)
        return rows

    def repair_edge_truncation(self, live, audio):
        """IndicConformer sometimes drops the first (rarely last) words of a 10-30 s segment. Where
        MMS and Indic-Transcribe both hear words the writer lacks (validate.detect_edge_truncation),
        decode the segment again in <= piece_s pause-split pieces and keep the new text only if the
        overhang is gone, it agrees with the independent checkers no worse than before (+0.03) and
        it is not more than 1.5x longer (no neighbouring-turn junk). Segments <= min_s cannot be
        split and stay flagged for review by validate. Experiments: 10 of 13 flagged segments repaired."""
        from ..textnorm import key_cer, phonetic_key
        from .validate import detect_edge_truncation

        et = self.cfg["validate"].get("edge_truncation") or {}
        rp = et.get("repair") or {}
        if not et.get("enabled", True) or not rp.get("enabled", True):
            return
        fam_of = {m: i for i, g in enumerate(self.cfg["asr"].get("families") or []) for m in g}
        fam = lambda m: fam_of.get(m, m)  # noqa: E731
        indep = lambda k: fam(k) != fam("indicconformer")  # noqa: E731

        def check(r, text):
            chk = {k: h["text"] for k, h in r["hyps"].items()
                   if k != "indicconformer" and h.get("text") and not h.get("truncated")}
            sec = max(0.3, r["duration"] * r.get("speech_ratio", 1.0))
            return detect_edge_truncation(text, chk, sec, et, indep), chk

        def agree(text, chk):
            ks = [key_cer(phonetic_key(text), phonetic_key(t)) for k, t in chk.items() if indep(k)]
            return min(ks) if ks else 1.0

        piece_s, min_s = rp.get("piece_s", 8.0), rp.get("min_s", 8.0)
        todo = {}
        for r in live:
            h = r["hyps"].get("indicconformer")
            if h and h.get("text") and r["duration"] > min_s:
                flag, _ = check(r, h["text"])
                if flag:
                    todo[r["segment_id"]] = (r, flag)
        if not todo:
            return
        trial = [{"segment_id": sid, "lang": r["lang"], "hyps": {}} for sid, (r, _) in todo.items()]
        self.indicconformer(trial, audio, piece_s=piece_s)
        fixed = 0
        for t in trial:
            r, flag = todo[t["segment_id"]]
            new = (t["hyps"].get("indicconformer") or {}).get("text", "")
            if not new:
                continue
            old = r["hyps"]["indicconformer"]["text"]
            again, chk = check(r, new)
            if (not again and agree(new, chk) <= agree(old, chk) + 0.03
                    and len(phonetic_key(new)) <= 1.5 * len(phonetic_key(old))):
                r["hyps"]["indicconformer"] = {**r["hyps"]["indicconformer"], **t["hyps"]["indicconformer"],
                                               "edge_repaired": sorted(flag), "text_before_repair": old}
                fixed += 1
        log.info("indicconformer edge repair: %d flagged, %d repaired (pieces <= %.0f s)", len(todo), fixed, piece_s)

    def unresolved(self, rows, live, esc, later) -> set:
        """Segments the cheap tier cannot settle: validate + decide on a copy of the rows, and
        everything not accepted with a clear margin (and long enough) goes to the next tier."""
        import copy

        from .decide import Decide
        from .validate import Validate

        trial = Decide(self.cfg).run(Validate(self.cfg).run(copy.deepcopy(rows)))
        bar = self.cfg["decide"]["accept_score"] + esc.get("margin", 0.15)
        settled = {r["segment_id"] for r in trial if r.get("status") == "accepted"
                   and r.get("quality_score", 0) >= bar and r["duration"] >= esc.get("min_duration", 2.0)}
        return {r["segment_id"] for r in live if r["segment_id"] not in settled
                and any(later(r, m) for m in panel_for(self.cfg, r["lang"]))}

    def run_cached(self, name, todo, audio, runner):
        cache = HypCache(self.dir / "hyp_cache", name, model_signature(self.cfg, name, self.device))
        missing = []
        for r in todo:
            h = cache.get(r)
            if h is None:
                missing.append(r)
            else:
                r["hyps"][name] = dict(h)
        log.info("%s: %d segments, %d from cache, %d to decode", name, len(todo), len(todo) - len(missing), len(missing))
        self.models_used[name] = cache.sig
        if missing:
            runner(missing, audio)
            cache.put(missing, name)
        if self.device == "cuda":
            import gc

            import torch
            gc.collect()
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ MMS helpers
    def mms(self):
        if self._mms is None:
            import torch
            from transformers import AutoProcessor, Wav2Vec2ForCTC

            name = "facebook/mms-1b-all"
            proc = AutoProcessor.from_pretrained(name)
            model = Wav2Vec2ForCTC.from_pretrained(name).to(self.device).eval()
            self._mms = (proc, model, {"lang": None})
            self.models_used["mms"] = name
        return self._mms

    def set_adapter(self, iso3) -> bool:
        proc, model, state = self.mms()
        if state["lang"] == iso3:
            return True
        try:
            proc.tokenizer.set_target_lang(MMS_ADAPTER.get(iso3, iso3))
            model.load_adapter(MMS_ADAPTER.get(iso3, iso3))
        except Exception as e:
            log.warning("mms: no adapter for %s (%s)", iso3, type(e).__name__)
            state["lang"] = None
            return False
        state["lang"] = iso3
        return True

    def mms_logprobs(self, a):
        import torch

        proc, model, _ = self.mms()
        x = proc(a, sampling_rate=16000, return_tensors="pt").input_values.to(self.device)
        with torch.no_grad():
            return torch.log_softmax(model(x).logits[0].float(), -1).cpu()

    def cached_logprobs(self, sid, lang, a):
        """(T, C) log-posteriors for one segment under one language adapter, kept in fp16."""
        key = (sid, lang)
        if key not in self.lp_cache:
            self.lp_cache[key] = self.mms_logprobs(a).half()
        return self.lp_cache[key].float()

    def free_mms(self):
        if self._mms is None:
            return
        import gc

        import torch

        proc = self._mms[0]
        self._mms = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self._tok_proc = proc  # tokenizer stays for CTC scoring

    # ------------------------------------------------------------------ A. language resolution
    def resolve_language(self, live, audio):
        rc = self.cfg["asr"].get("lang_resolution", {})
        if not rc.get("enabled", True):
            return
        cands = {}
        for r in live:
            c = [r["lang"]] + list(r.get("lang_by_model", {}).values()) + \
                [l for l, p in r.get("lang_top3", []) if p >= rc.get("min_candidate_prob", 0.1)]
            c = [l for l in dict.fromkeys(c) if l in ISO3]
            if len(c) > 1:
                cands[r["segment_id"]] = c
        if not cands:
            return
        conf = defaultdict(dict)
        by_lang = defaultdict(list)
        for sid, c in cands.items():
            for l in c:
                by_lang[l].append(sid)
        blank = self.mms()[0].tokenizer.pad_token_id
        for l, sids in by_lang.items():
            if not self.set_adapter(ISO3[l]):
                continue
            for sid in sids:
                lp = self.cached_logprobs(sid, l, audio[sid])
                best = lp.max(-1)
                nb = lp.argmax(-1) != blank
                conf[sid][l] = float(best.values[nb].mean()) if nb.any() else -10.0
        margin = rc.get("relabel_margin", 0.15)
        for r in live:
            sid = r["segment_id"]
            if sid not in conf or r["lang"] not in conf[sid]:
                continue
            scores = conf[sid]
            best_l = max(scores, key=scores.get)
            r["lang_ctc_conf"] = {k: round(v, 4) for k, v in scores.items()}
            if best_l == r["lang"]:
                continue
            votes = list(r.get("lang_by_model", {}).values()).count(best_l) + 1  # + the CTC vote
            if scores[best_l] - scores[r["lang"]] >= margin and votes >= 2:
                r["flags"].append(f"lid_relabelled_{r['lang']}_to_{best_l}")
                r["lang_before_resolution"] = r["lang"]
                r["lang"] = best_l
            else:
                r["flags"].append("lid_ctc_conflict")
        final = {r["segment_id"]: r["lang"] for r in live}
        self.lp_cache = {k: v for k, v in self.lp_cache.items() if final.get(k[0]) == k[1]}
        log.info("language resolution: %d ambiguous segments, %d relabelled", len(cands),
                 sum(1 for r in live if r.get("lang_before_resolution")))

    # ------------------------------------------------------------------ B. Whisper
    def whisper(self, live, audio):
        """`live`: the segments to decode (the panel already excludes unsupported languages)."""
        wc = self.cfg["asr"]["whisper"]
        if whisper_backend(self.cfg, self.device) == "faster-whisper":
            self._whisper_ct2(live, audio, wc)
        else:
            self._whisper_mlx(live, audio, wc)

    def _store_whisper(self, r, text, avg_lp, no_speech, lang):
        text = clean(text)
        r["hyps"]["whisper"] = {"text": text, "avg_logprob": round(float(avg_lp), 4),
                                "no_speech_prob": round(float(no_speech), 4),
                                "compression_ratio": round(compression_ratio(text), 4), "language_forced": lang}

    def _whisper_ct2(self, live, audio, wc):
        """Batched beam search directly on CTranslate2 (segments are <= 30 s, so each is a
        single Whisper window and can be batched across segments). Whisper is only asked for
        languages it supports - an unconstrained decode of an unsupported language is a
        transcript in some other language, i.e. noise for the agreement check."""
        import ctranslate2
        from faster_whisper import WhisperModel
        from faster_whisper.tokenizer import Tokenizer

        model = WhisperModel(wc["model"], device="cuda" if self.device == "cuda" else "cpu", compute_type=wc["compute_type"])
        fe = model.feature_extractor
        toks = {}

        def tok(lang):
            if lang not in toks:
                toks[lang] = Tokenizer(model.hf_tokenizer, True, task="transcribe", language=lang)
            return toks[lang]

        def decode(batch):
            feats = []
            for r in batch:
                a = audio[r["segment_id"]][:480000]
                feats.append(fe(np.pad(a, (0, 480000 - len(a))))[:, :3000])  # pad audio to 30 s, as Whisper does
            x = ctranslate2.StorageView.from_array(np.ascontiguousarray(np.stack(feats).astype(np.float32)))
            enc = model.model.encode(x, to_cpu=False)
            prompts = [list(tok(r["lang"]).sot_sequence) + [tok(r["lang"]).no_timestamps] for r in batch]
            return model.model.generate(enc, prompts, beam_size=wc["beam_size"], return_scores=True,
                                        return_no_speech_prob=True, max_length=448, suppress_blank=True,
                                        suppress_tokens=[-1])

        def run(batch):
            try:
                res = decode(batch)
            except RuntimeError as e:  # out of GPU memory: split the batch and retry
                if "out of memory" not in str(e).lower() or len(batch) == 1:
                    raise
                h = len(batch) // 2
                log.warning("whisper: OOM at batch %d, splitting", len(batch))
                run(batch[:h]); run(batch[h:])  # noqa: E702
                return
            for r, out in zip(batch, res):
                t = tok(r["lang"])
                text = t.decode([i for i in out.sequences_ids[0] if i < t.eot])
                self._store_whisper(r, text, out.scores[0], out.no_speech_prob, r["lang"])

        todo = sorted([r for r in live if r["lang"] in WHISPER_LANGS], key=lambda r: r["duration"])
        skipped = len(live) - len(todo)
        if skipped:
            log.info("whisper: %d segments in languages Whisper does not support - MMS only", skipped)
        bs = self.cfg["asr"].get("batch_size", 16)
        for i in range(0, len(todo), bs):
            run(todo[i:i + bs])
            if (i // bs) % 20 == 0:
                log.info("whisper %d/%d", i + bs, len(todo))

    def _whisper_mlx(self, live, audio, wc):
        import mlx_whisper

        repo = f"mlx-community/whisper-{wc['model']}-mlx"
        for k, r in enumerate(live):
            if r["lang"] not in WHISPER_LANGS:
                continue
            lang = r["lang"]
            res = mlx_whisper.transcribe(audio[r["segment_id"]], path_or_hf_repo=repo, language=lang,
                                         temperature=wc["temperature"],
                                         condition_on_previous_text=wc["condition_on_previous_text"],
                                         without_timestamps=True, verbose=None)
            segs = res["segments"]
            w = np.array([max(s["end"] - s["start"], 1e-3) for s in segs]) if segs else np.array([1.0])
            self._store_whisper(r, " ".join(s["text"] for s in segs),
                                np.average([s["avg_logprob"] for s in segs], weights=w) if segs else -10.0,
                                max([s["no_speech_prob"] for s in segs], default=1.0), lang)
            if k % 200 == 0:
                log.info("whisper %d/%d", k, len(live))

    # ------------------------------------------------------------------ IndicConformer
    def indicconformer(self, todo, audio, piece_s=None):
        """ONNX encoder + RNNT (or CTC) decoder. Built from a local copy of the checkpoint when
        `local_dir` exists (the model is gated: copying the weights lets a GPU box run it
        without the Hugging Face token), else downloaded at the pinned revision."""
        import importlib.util
        import sys

        import torch

        c = self.cfg["asr"]["indicconformer"]
        loc = self.cfg.root / c["local_dir"] if c.get("local_dir") else None
        if not (loc and (loc / "assets").exists()):
            from huggingface_hub import snapshot_download
            loc = Path(snapshot_download(c["model"], revision=c["revision"]))
        if not hasattr(torch.jit, "load"):  # torch >= 2.16 keeps the TorchScript loader only here
            from torch.jit._serialization import load as _jit_load
            torch.jit.load = _jit_load
        spec = importlib.util.spec_from_file_location("indicconformer_onnx", loc / "model_onnx.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        model = mod.IndicASRModel(mod.IndicASRConfig(ts_folder=str(loc), FRAME_DURATION_MS=0.08))
        log.info("indicconformer: loaded from %s (providers %s)", loc,
                 model.models["encoder"].get_providers()[0])
        def decode(wav, lang):
            with torch.no_grad():
                t = model(torch.from_numpy(wav)[None], lang, c["decoding"])
            return clean(t if isinstance(t, str) else t[0])

        # Long-form guard: on segments over ~15 s the RNNT decoder sometimes skips whole
        # stretches of speech (12-20% of them on this corpus). Such segments are also decoded
        # in pause-split pieces, and the pieces win only when the whole-segment text is clearly
        # shorter; decoding in pieces costs a little accuracy where nothing was dropped.
        lf = c.get("long_form") or {}
        failed = rescued = 0
        for k, r in enumerate(sorted(todo, key=lambda r: r["lang"])):
            try:
                wav = audio[r["segment_id"]]
                if piece_s:            # forced pieces (edge-truncation repair): no whole-segment pass
                    pieces = split_at_pauses(wav, max_s=piece_s, min_s=min(3.0, piece_s / 2))
                    text = " ".join(t for t in (decode(p, r["lang"]) for p in pieces) if t)
                    r["hyps"]["indicconformer"] = {"text": text, "long_form_pieces": len(pieces)}
                    continue
                text, hyp = decode(wav, r["lang"]), {}
                if lf and len(wav) > lf["max_piece_s"] * 16000:
                    pieces = split_at_pauses(wav, max_s=lf["max_piece_s"], min_s=lf.get("min_piece_s", 3.0))
                    joined = " ".join(t for t in (decode(p, r["lang"]) for p in pieces) if t)
                    if len(text) < lf["keep_whole_ratio"] * len(joined):
                        text, hyp = joined, {"long_form_pieces": len(pieces)}
                        rescued += 1
                r["hyps"]["indicconformer"] = {"text": text, **hyp}
            except Exception as e:  # one bad segment must not stop the corpus
                failed += 1
                log.debug("indicconformer failed on %s: %s", r["segment_id"], e)
            if k % 250 == 0:
                log.info("indicconformer %d/%d", k, len(todo))
        if failed:
            log.warning("indicconformer: %d segments failed", failed)
        if rescued:
            log.info("indicconformer: %d long segments decoded in pieces (whole-segment text was cut short)", rescued)
        del model

    # ------------------------------------------------------------------ Qwen3-ASR
    def qwen(self, todo, audio):
        """Qwen3-ASR with the language forced (its auto-detect turns unsupported Indian
        languages into Hindi-script or romanised text - see experiments/qwen3_asr_eval.json)."""
        import torch
        from huggingface_hub import snapshot_download
        from qwen_asr import Qwen3ASRModel

        c = self.cfg["asr"]["qwen"]
        loc = snapshot_download(c["model"], revision=c["revision"])
        dtype = getattr(torch, c.get("dtype", "float16"))
        bs = c.get("batch_size", 8)
        model = Qwen3ASRModel.from_pretrained(loc, dtype=dtype, device_map="cuda:0" if self.device == "cuda" else self.device,
                                              max_inference_batch_size=bs, max_new_tokens=c.get("max_new_tokens", 448))
        names = c["languages"]
        todo = sorted(todo, key=lambda r: r["duration"])

        def put(batch, res):
            for r, o in zip(batch, res):
                r["hyps"]["qwen"] = {"text": clean(o.text), "language_detected": getattr(o, "language", None)}

        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            try:
                put(batch, model.transcribe(audio=[(audio[r["segment_id"]], 16000) for r in batch],
                                            language=[names[r["lang"]] for r in batch]))
            except Exception as e:  # fall back to one at a time (e.g. OOM on the longest batch)
                log.warning("qwen: batch of %d failed (%s), decoding one by one", len(batch), type(e).__name__)
                for r in batch:
                    try:
                        put([r], model.transcribe(audio=(audio[r["segment_id"]], 16000), language=names[r["lang"]]))
                    except Exception as e2:
                        log.debug("qwen failed on %s: %s", r["segment_id"], e2)
            if (i // bs) % 25 == 0:
                log.info("qwen %d/%d", i + bs, len(todo))
        del model

    # ------------------------------------------------------------------ Indic-Transcribe-core
    def indictranscribe(self, todo, audio):
        """Bodhan AI Indic-Transcribe-core through its own wrapper (one clip per call, greedy,
        language forced). `return_lid` also records the model's own language guess, so a
        disagreement with our label is visible rather than silent."""
        import sys

        import torch
        from huggingface_hub import snapshot_download

        c = self.cfg["asr"]["indictranscribe"]
        loc = snapshot_download(c["model"], revision=c["revision"], ignore_patterns=["nemo/*", "banner.png"])
        if loc not in sys.path:
            sys.path.insert(0, loc)  # the model code ships inside the checkpoint and imports itself flat
        from indic_transcribe import IndicTranscribe

        dt = c.get("dtype", "auto")
        dtype = None if dt == "auto" else getattr(torch, dt)
        device = "cuda" if self.device == "cuda" else self.device
        asr = IndicTranscribe.from_pretrained(loc, device=device, dtype=dtype)
        log.info("indictranscribe: loaded on %s (%s)", device, next(asr.model.parameters()).dtype)
        failed = 0
        for k, r in enumerate(sorted(todo, key=lambda r: r["lang"])):
            try:
                text, lid = asr.transcribe(audio[r["segment_id"]], lang=r["lang"], mode=c.get("mode", "native"),
                                           return_lid=True)
                top = [(l, round(float(p), 4)) for l, p in (lid or {}).get("topk", [])[:3]]
                r["hyps"]["indictranscribe"] = {"text": clean(text), "lid_top": top}
            except Exception as e:  # one bad segment must not stop the corpus
                failed += 1
                log.debug("indictranscribe failed on %s: %s", r["segment_id"], e)
            if k % 250 == 0:
                log.info("indictranscribe %d/%d", k, len(todo))
        if failed:
            log.warning("indictranscribe: %d segments failed", failed)
        del asr

    # ------------------------------------------------------------------ C. MMS transcription + scoring
    def mms_transcribe(self, live, audio):
        proc, _, _ = self.mms()
        self.by_lang = defaultdict(list)
        for r in live:
            self.by_lang[ISO3.get(r["lang"])].append(r)
        for iso3, group in self.by_lang.items():
            if iso3 is None or not self.set_adapter(iso3):
                log.warning("mms: %d segments in %s get no CTC transcript/score", len(group), iso3)
                continue
            blank = proc.tokenizer.pad_token_id
            for r in group:
                lp = self.cached_logprobs(r["segment_id"], r["lang"], audio[r["segment_id"]])
                best = lp.max(-1)
                nb = best.indices != blank
                if "mms" not in r.get("asr_panel", ["mms"]):
                    continue  # posteriors kept for scoring, but MMS does not vote on this language
                r["hyps"]["mms"] = {"text": clean(proc.decode(best.indices.tolist())),
                                    "frame_conf": round(float(best.values[nb].exp().mean()) if nb.any() else 0.0, 4)}
            log.info("mms: %s transcribed (%d segments)", iso3, len(group))

    def score_all(self, live, keep: bool = False):
        """CTC forced-alignment score of every hypothesis under the stored MMS posteriors
        (`keep`: the posteriors stay for a second pass after escalation)."""
        proc = getattr(self, "_tok_proc", None) or self.mms()[0]
        tok = proc.tokenizer
        for iso3, group in self.by_lang.items():
            if iso3 is None:
                continue
            try:
                tok.set_target_lang(MMS_ADAPTER.get(iso3, iso3))
            except Exception:
                continue
            for r in group:
                key = (r["segment_id"], r["lang"])
                if key not in self.lp_cache:
                    continue
                lp = self.lp_cache[key].float()
                for h in r["hyps"].values():
                    h.update(ctc_score(lp, h["text"], tok, tok.pad_token_id))
        if not keep:
            self.lp_cache = {}


def ctc_score(lp, text, tok, blank) -> dict:
    """Per-character log-likelihood of `text` under the CTC posteriors `lp` (T, C).

    Characters outside the model's vocabulary are dropped and counted (`ctc_oov`): a high
    share means the text is in a script the acoustic model cannot read — on its own strong
    evidence of a wrong-script or wrong-language output.
    """
    import torch
    import torch.nn.functional as F

    norm = normalize(text)
    chars = [c for c in norm if not c.isspace()]
    if not chars:
        return {"ctc_score": None, "ctc_oov": None}
    ids = tok(norm).input_ids
    delim = tok.convert_tokens_to_ids(tok.word_delimiter_token)
    target = [i for i in ids if i not in (tok.unk_token_id, blank)]
    known = len([i for i in target if i != delim])
    oov = max(0.0, 1 - known / len(chars))
    if not target:
        return {"ctc_score": -20.0, "ctc_oov": round(oov, 4)}
    T = lp.shape[0]
    try:
        loss = F.ctc_loss(lp[:, None, :], torch.tensor([target]), torch.tensor([T]), torch.tensor([len(target)]),
                          blank=blank, reduction="sum", zero_infinity=False).item()
    except RuntimeError:
        loss = float("inf")
    score = -loss / len(target) if np.isfinite(loss) else -20.0
    return {"ctc_score": round(max(score, -20.0), 4), "ctc_oov": round(oov, 4)}
