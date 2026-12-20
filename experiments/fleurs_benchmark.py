"""Ground-truth accuracy of every panel model, per language, on Google FLEURS (CC-BY-4.0).

The curated corpus has no human transcripts, so model quality inside the pipeline is measured
by agreement. This benchmark gives the missing anchor: word and character error rates against
human references, for the same models, revisions and decoding settings the pipeline uses.

Caveats, stated up front:
  * FLEURS is read Wikipedia sentences, not phone conversations: scores are best-case.
  * MMS-1B-all was fine-tuned on FLEURS among other data, so its scores are inflated. Other
    models may have seen FLEURS train (never test) data.
  * Only the first N test utterances of each language are used (the archive is streamed and
    the download stops there), so per-language intervals are wide.

    python experiments/fleurs_benchmark.py fetch --n 50
    python experiments/fleurs_benchmark.py decode --model indicconformer --device cpu
    python experiments/fleurs_benchmark.py decode --model indictranscribe --device mps
    python experiments/fleurs_benchmark.py decode --model whisper --device cuda     # beam 5, as the pipeline
    python experiments/fleurs_benchmark.py decode --model qwen --device cuda        # Hindi and English only
    python experiments/fleurs_benchmark.py decode --model mms --device cuda
    python experiments/fleurs_benchmark.py score
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "bench" / "fleurs"       # git-ignored (data/)
OUT = ROOT / "experiments" / "fleurs"
LANGS = {"hi": "hi_in", "kn": "kn_in", "gu": "gu_in", "bn": "bn_in", "ta": "ta_in",
         "te": "te_in", "mr": "mr_in", "en": "en_us"}
REPO = "google/fleurs"


def fetch(n: int):
    """Stream each language's test archive and stop after n clips: only that prefix is downloaded."""
    import soundfile as sf
    from huggingface_hub import hf_hub_download, hf_hub_url
    from huggingface_hub.utils import get_session

    for lang, cfg in LANGS.items():
        d = DATA / lang
        d.mkdir(parents=True, exist_ok=True)
        if len(list(d.glob("*.wav"))) >= n and (d / "refs.json").exists():
            print(lang, "already fetched"); continue
        tsv = hf_hub_download(REPO, f"data/{cfg}/test.tsv", repo_type="dataset")
        refs = {}
        with open(tsv, encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                # id, file_name, raw_transcription, transcription, phonemes, num_samples, gender
                refs[row[1]] = {"raw": row[2], "norm": row[3]}
        url = hf_hub_url(REPO, f"data/{cfg}/audio/test.tar.gz", repo_type="dataset")
        got, nbytes = {}, 0
        with get_session().get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            resp.raw.decode_content = False
            counted = _Counting(resp.raw)
            with tarfile.open(fileobj=counted, mode="r|gz") as tar:
                for m in tar:
                    name = Path(m.name).name                      # never trust archive paths
                    if not (m.isfile() and name.endswith(".wav") and name in refs):
                        continue
                    wav, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                    if sr != 16000:
                        raise ValueError(f"{name}: {sr} Hz")
                    sf.write(d / name, wav, sr)
                    got[name] = refs[name]
                    if len(got) >= n:
                        break
            nbytes = counted.n
        with open(d / "refs.json", "w", encoding="utf-8") as f:
            json.dump(got, f, ensure_ascii=False, indent=1)
        print(f"{lang}: {len(got)} clips, {nbytes / 1e6:.0f} MB downloaded")


class _Counting(io.RawIOBase):
    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def readable(self):
        return True

    def readinto(self, b):
        chunk = self.raw.read(len(b))
        if not chunk:
            return 0
        b[:len(chunk)] = chunk
        self.n += len(chunk)
        return len(chunk)


def load_clips():
    import soundfile as sf

    rows, audio = [], {}
    for lang in LANGS:
        d = DATA / lang
        if not (d / "refs.json").exists():
            continue
        for name in json.load(open(d / "refs.json", encoding="utf-8")):
            sid = f"fleurs_{lang}_{Path(name).stem}"
            wav, _ = sf.read(d / name, dtype="float32")
            audio[sid] = wav
            rows.append({"segment_id": sid, "lang": lang, "duration": len(wav) / 16000, "hyps": {},
                         "hard_fail": None, "flags": []})
    return rows, audio


def decode(model: str, device: str, overrides=(), tag: str = ""):
    from asrcurate.common import load_config, setup_logging
    from asrcurate.stages.asr import Transcribe, panel_for

    setup_logging("INFO")
    cfg = load_config(str(ROOT / "configs/default.yaml"), [f"run.device={device}", *overrides])
    rows, audio = load_clips()
    rows = [r for r in rows if model in panel_for(cfg, r["lang"])]
    t = Transcribe(cfg)
    t0 = time.time()
    if model == "mms":
        t.lp_cache = {}
        for r in rows:
            r["asr_panel"] = panel_for(cfg, r["lang"])
        t.mms_transcribe(rows, audio)
    else:
        {"whisper": t.whisper, "indicconformer": t.indicconformer, "qwen": t.qwen,
         "indictranscribe": t.indictranscribe}[model](rows, audio)
    dt = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{model}_{tag}" if tag else model
    with open(OUT / f"hyps_{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"segment_id": r["segment_id"], "lang": r["lang"],
                                "text": (r["hyps"].get(model) or {}).get("text")}, ensure_ascii=False) + "\n")
    secs = sum(r["duration"] for r in rows)
    print(f"DECODED {name}: {len(rows)} clips, {secs / 60:.1f} min audio in {dt:.0f} s on {device} "
          f"({secs / max(dt, 1e-6):.1f}x real time)")
    timing = OUT / "timing.json"
    t_all = json.loads(timing.read_text()) if timing.exists() else {}
    t_all[name] = {"clips": len(rows), "audio_s": round(secs, 1), "wall_s": round(dt, 1), "device": device,
                   "x_real_time": round(secs / max(dt, 1e-6), 2)}
    timing.write_text(json.dumps(t_all, indent=1))


def score():
    import jiwer

    from asrcurate.textnorm import normalize

    refs = {}
    for lang in LANGS:
        p = DATA / lang / "refs.json"
        if p.exists():
            for name, v in json.load(open(p, encoding="utf-8")).items():
                refs[f"fleurs_{lang}_{Path(name).stem}"] = (lang, v["norm"])
    results, table = defaultdict(dict), []
    for hp in sorted(OUT.glob("hyps_*.jsonl")):
        model = hp.stem[5:]
        per = defaultdict(lambda: {"ref": [], "hyp": [], "ref_nd": [], "hyp_nd": [], "missing": 0})
        for line in open(hp, encoding="utf-8"):
            h = json.loads(line)
            if h["segment_id"] not in refs:
                continue
            lang, ref = refs[h["segment_id"]]
            rn, hn = normalize(ref), normalize(h.get("text") or "")
            if not rn:
                continue
            if not h.get("text"):
                per[lang]["missing"] += 1
            per[lang]["ref"].append(rn); per[lang]["hyp"].append(hn)
            if not any(c.isdigit() for c in ref):        # numbers: words vs digits is a convention, not an error
                per[lang]["ref_nd"].append(rn); per[lang]["hyp_nd"].append(hn)
        for lang, v in per.items():
            res = {"n": len(v["ref"]), "missing": v["missing"],
                   "wer": round(jiwer.wer(v["ref"], v["hyp"]), 4), "cer": round(jiwer.cer(v["ref"], v["hyp"]), 4),
                   "n_no_digits": len(v["ref_nd"])}
            if v["ref_nd"]:
                res["wer_no_digits"] = round(jiwer.wer(v["ref_nd"], v["hyp_nd"]), 4)
                res["cer_no_digits"] = round(jiwer.cer(v["ref_nd"], v["hyp_nd"]), 4)
            results[lang][model] = res
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(OUT / "results.json", "w"), indent=1)
    models = sorted({m for v in results.values() for m in v})
    md = ["# FLEURS benchmark: word / character error rate per model and language", "",
          "Lower is better. WER / CER on utterances whose reference has no digits (digit-vs-word "
          "spelling is a convention, not an error); `n` clips per language. Best model per language in bold.", "",
          "| language | n | " + " | ".join(models) + " |", "|---|---:|" + "---:|" * len(models)]
    for lang in LANGS:
        if lang not in results:
            continue
        cells = {m: results[lang][m] for m in models if m in results[lang]}
        best = min(cells, key=lambda m: cells[m].get("wer_no_digits", 9)) if cells else None
        n = max(c.get("n_no_digits", 0) for c in cells.values())
        row = []
        for m in models:
            c = cells.get(m)
            txt = "—" if not c or "wer_no_digits" not in c else f"{c['wer_no_digits']:.1%} / {c['cer_no_digits']:.1%}"
            row.append(f"**{txt}**" if m == best and c else txt)
        md.append(f"| {lang} | {n} | " + " | ".join(row) + " |")
    md += ["", "Caveats: read speech (best case for every model); MMS-1B-all was fine-tuned on FLEURS, so "
           "its numbers are optimistic; first-N test utterances only."]
    (OUT / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "decode", "score"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--model")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--set", action="append", default=[], help="config override, e.g. asr.indicconformer.decoding=ctc")
    ap.add_argument("--tag", default="", help="suffix for the hypothesis file, e.g. ctc")
    a = ap.parse_args()
    {"fetch": lambda: fetch(a.n), "decode": lambda: decode(a.model, a.device, a.set, a.tag), "score": score}[a.cmd]()
