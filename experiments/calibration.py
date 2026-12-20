"""Does model agreement predict real accuracy? Calibrating the accept signal against human references.

The pipeline accepts a transcript when an independent model wrote nearly the same thing. On our
calls there is no human reference, so the link between "agreement" and "accuracy" has to be
measured elsewhere. Clean FLEURS is too easy for that: almost every clip agrees closely
(90% within 10% CER), while on our calls the median accepted clip is at 17%. So this experiment
makes FLEURS look like our calls first:

  1. cut background noise out of our own recordings (the gaps between speech segments);
  2. mix it into every Indian-language FLEURS test clip at 10, 5 and 0 dB SNR;
  3. transcribe clean + noisy copies with the pipeline's writer (IndicConformer) and its
     tier-1 independent checker (MMS), exactly as the pipeline runs them;
  4. per clip, compare the pipeline's agreement signal (`agreement_cer`: CER between the
     writer's text and the checker's) with the writer's true WER against the human reference;
  5. fit a monotone (isotonic) curve agreement -> expected WER, and apply it to the real
     accepted clips: an estimated WER for the accepted set, per language and per tier.

Caveats, stated up front: FLEURS is read speech, so even noisy copies are easier than real
conversation (no overlap, disfluency, code-mixing); MMS was fine-tuned on FLEURS training data,
so its agreement with the writer is likely better here than on calls. Treat estimates as
optimistic, and the curve's *shape* (does lower disagreement mean fewer errors?) as the finding.

    python experiments/calibration.py decode      # ~25 min on an M4 (writer on CPU, MMS on MPS)
    python experiments/calibration.py analyse     # tables, curve, estimate for the real corpus
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FLEURS = ROOT / "data/bench/fleurs"
OUT = ROOT / "experiments/calibration"
LANGS = ["bn", "gu", "hi", "kn", "mr", "ta", "te"]
SNRS = [10, 5, 0]
SR = 16000
BINS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 10.0]


def fleurs_clips():
    import soundfile as sf
    clips = []
    for lang in LANGS:
        for name, ref in json.load(open(FLEURS / lang / "refs.json", encoding="utf-8")).items():
            if any(c.isdigit() for c in ref["norm"]):
                continue          # digits vs words is a writing convention, not an error (as the benchmark)
            wav, sr = sf.read(FLEURS / lang / name, dtype="float32")
            assert sr == SR
            clips.append({"id": f"fleurs_{lang}_{Path(name).stem}", "lang": lang, "ref": ref["norm"], "wav": wav})
    return clips


def call_noise(n_max=400, seed=0):
    """Non-speech stretches of our own recordings: gaps of >= 1.5 s between speech segments."""
    import soundfile as sf
    by_src = defaultdict(list)
    for line in open(ROOT / "data/work/segment/manifest.jsonl", encoding="utf-8"):
        r = json.loads(line)
        by_src[r["audio_path"]].append((r["start"], r["end"]))
    gaps = []
    for path, spans in by_src.items():
        spans.sort()
        for (_, e0), (s1, _) in zip(spans, spans[1:]):
            if s1 - e0 >= 1.5:
                gaps.append((path, e0 + 0.3, s1 - 0.3))
    random.Random(seed).shuffle(gaps)
    out = []
    for path, a, b in gaps:
        info = sf.info(ROOT / "data/work" / path)
        x, _ = sf.read(ROOT / "data/work" / path, start=int(a * info.samplerate), stop=int(b * info.samplerate),
                       dtype="float32", always_2d=True)
        x = x.mean(1)
        if info.samplerate != SR:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(info.samplerate, SR)
            x = resample_poly(x, SR // g, info.samplerate // g).astype("float32")
        rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
        if -65 <= rms <= -30:    # real background, not digital silence and not loud leftover speech
            out.append(x)
        if len(out) >= n_max:
            break
    return out


def mix(speech, noise, snr_db, rng):
    reps = int(np.ceil(len(speech) / len(noise)))
    n = np.tile(noise, reps)
    off = rng.randrange(0, len(n) - len(speech) + 1)
    n = n[off:off + len(speech)]
    ps, pn = np.mean(speech ** 2), np.mean(n ** 2) + 1e-12
    y = speech + n * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    peak = np.abs(y).max()
    return (y / peak * 0.95 if peak > 0.99 else y).astype("float32")


def decode():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from asrcurate.common import load_config, setup_logging
    from asrcurate.stages.asr import Transcribe, panel_for

    setup_logging("INFO")
    clips = fleurs_clips()
    noise = call_noise()
    print(f"{len(clips)} FLEURS clips, {len(noise)} noise stretches from our calls", flush=True)
    rng = random.Random(1)
    rows, audio = [], {}
    for c in clips:
        for snr in SNRS:
            sid = f"{c['id']}__snr{snr}"
            audio[sid] = mix(c["wav"], noise[rng.randrange(len(noise))], snr, rng)
            rows.append({"segment_id": sid, "lang": c["lang"], "duration": len(c["wav"]) / SR, "hyps": {}})
    OUT.mkdir(parents=True, exist_ok=True)
    timing = {}
    cfg = load_config(str(ROOT / "configs/default.yaml"), ["run.device=cpu"])
    t0 = time.time()
    Transcribe(cfg).indicconformer(rows, audio)
    timing["indicconformer"] = round(time.time() - t0, 1)
    cfg = load_config(str(ROOT / "configs/default.yaml"), ["run.device=mps"])
    t = Transcribe(cfg)
    t.lp_cache = {}
    for r in rows:
        r["asr_panel"] = panel_for(cfg, r["lang"])
    t0 = time.time()
    t.mms_transcribe(rows, audio)
    timing["mms"] = round(time.time() - t0, 1)
    with open(OUT / "hyps_noisy.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"segment_id": r["segment_id"], "lang": r["lang"],
                                "indicconformer": (r["hyps"].get("indicconformer") or {}).get("text"),
                                "mms": (r["hyps"].get("mms") or {}).get("text")}, ensure_ascii=False) + "\n")
    print("DECODED", len(rows), "noisy clips", timing, flush=True)


def points():
    """One point per (clip, condition): agreement signal and the writer's true error."""
    import jiwer
    from asrcurate.textnorm import cer, normalize

    refs = {c["id"]: (c["lang"], c["ref"]) for c in _refs_only()}
    hyp = lambda m: {json.loads(l)["segment_id"]: json.loads(l)["text"] for l in open(ROOT / f"experiments/fleurs/hyps_{m}.jsonl", encoding="utf-8")}  # noqa: E731
    clean_w, clean_m = hyp("indicconformer"), hyp("mms")
    pts = []
    for sid, (lang, ref) in refs.items():
        if sid in clean_w and sid in clean_m:
            pts.append((sid, lang, "clean", ref, clean_w[sid] or "", clean_m[sid] or ""))
    for line in open(OUT / "hyps_noisy.jsonl", encoding="utf-8"):
        h = json.loads(line)
        base, snr = h["segment_id"].rsplit("__", 1)
        pts.append((base, h["lang"], snr, refs[base][1], h["indicconformer"] or "", h["mms"] or ""))
    out = []
    for sid, lang, cond, ref, w, m in pts:
        r, hw = normalize(ref), normalize(w)
        out.append({"id": sid, "lang": lang, "cond": cond, "ref_words": len(r.split()),
                    "errors": round(jiwer.wer(r, hw) * len(r.split())) if hw else len(r.split()),
                    "wer": jiwer.wer(r, hw) if hw else 1.0, "cer": jiwer.cer(r, hw) if hw else 1.0,
                    "agreement_cer": cer(w, m) if hw else 1.0})   # same call and argument order as validate.py
    return out


def _refs_only():
    for lang in LANGS:
        for name, ref in json.load(open(FLEURS / lang / "refs.json", encoding="utf-8")).items():
            if not any(c.isdigit() for c in ref["norm"]):
                yield {"id": f"fleurs_{lang}_{Path(name).stem}", "lang": lang, "ref": ref["norm"]}


def corpus_wer(ps):
    return sum(p["errors"] for p in ps) / max(1, sum(p["ref_words"] for p in ps))


def boot_ci(ps, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    e = np.array([p["errors"] for p in ps])
    w = np.array([p["ref_words"] for p in ps])
    s = [e[i].sum() / max(1, w[i].sum()) for i in (rng.integers(0, len(ps), len(ps)) for _ in range(n))]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def analyse():
    from scipy.stats import spearmanr
    from sklearn.isotonic import IsotonicRegression

    pts = points()
    res = {"n_points": len(pts), "n_clips": len({p["id"] for p in pts})}
    # 1. rank correlation, per condition and pooled
    res["spearman"] = {}
    for cond in ["clean", "snr10", "snr5", "snr0", "all"]:
        ps = [p for p in pts if cond == "all" or p["cond"] == cond]
        res["spearman"][cond] = {"rho": round(float(spearmanr([p["agreement_cer"] for p in ps], [p["wer"] for p in ps]).correlation), 3),
                                 "n": len(ps), "writer_wer": round(corpus_wer(ps), 4),
                                 "median_agreement_cer": round(float(np.median([p["agreement_cer"] for p in ps])), 3)}
    # 2. the curve: writer WER by agreement band (all conditions pooled)
    res["bands"] = []
    for lo, hi in zip(BINS, BINS[1:]):
        ps = [p for p in pts if lo <= p["agreement_cer"] < hi]
        if ps:
            ci = boot_ci(ps)
            res["bands"].append({"band": f"{lo:.2f}-{hi:.2f}" if hi < 5 else f">= {lo:.2f}", "n": len(ps),
                                 "wer": round(corpus_wer(ps), 4), "ci": [round(ci[0], 4), round(ci[1], 4)],
                                 "share_wer_le_20": round(float(np.mean([p["wer"] <= 0.20 for p in ps])), 3)})
    # 3. accept-at-threshold table: what an accept rule on agreement_cer alone would give
    res["thresholds"] = []
    for t in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        a = [p for p in pts if p["agreement_cer"] <= t]
        b = [p for p in pts if p["agreement_cer"] > t]
        res["thresholds"].append({"t": t, "kept": round(len(a) / len(pts), 3), "wer_kept": round(corpus_wer(a), 4) if a else None,
                                  "wer_dropped": round(corpus_wer(b), 4) if b else None})
    # 4. per-language curve (coarse bands; ~160 points each)
    res["by_lang"] = {}
    for lang in LANGS:
        ps = [p for p in pts if p["lang"] == lang]
        lo_ = [p for p in ps if p["agreement_cer"] <= 0.10]
        mid = [p for p in ps if 0.10 < p["agreement_cer"] <= 0.25]
        hi_ = [p for p in ps if p["agreement_cer"] > 0.25]
        res["by_lang"][lang] = {"n": len(ps), "rho": round(float(spearmanr([p["agreement_cer"] for p in ps], [p["wer"] for p in ps]).correlation), 3),
                                "wer_le_10": round(corpus_wer(lo_), 4) if lo_ else None, "n_le_10": len(lo_),
                                "wer_10_25": round(corpus_wer(mid), 4) if mid else None, "n_10_25": len(mid),
                                "wer_gt_25": round(corpus_wer(hi_), 4) if hi_ else None, "n_gt_25": len(hi_)}
    # 5. isotonic map agreement -> expected WER, applied to the real accepted clips
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
        [p["agreement_cer"] for p in pts], [p["wer"] for p in pts], sample_weight=[p["ref_words"] for p in pts])
    grid = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75]
    res["isotonic"] = {str(g): round(float(iso.predict([g])[0]), 4) for g in grid}
    real = [json.loads(l) for l in open(ROOT / "data/work/fillers/manifest.jsonl", encoding="utf-8")]
    acc = [r for r in real if r["status"] == "accepted" and r.get("agreement_cer") is not None]
    for r in acc:
        r["_est"] = float(iso.predict([r["agreement_cer"]])[0])
        r["_words"] = max(1, len((r.get("text_normalized") or "").split()))
    est = lambda rs: sum(r["_est"] * r["_words"] for r in rs) / max(1, sum(r["_words"] for r in rs))  # noqa: E731
    res["real_accepted"] = {"n": len(acc), "hours": round(sum(r["duration"] for r in acc) / 3600, 3), "est_wer": round(est(acc), 4),
                            "by_lang": {l: {"n": len(rs), "est_wer": round(est(rs), 4)}
                                        for l in sorted({r["lang"] for r in acc}) for rs in [[r for r in acc if r["lang"] == l]] if len(rs) >= 20},
                            "by_tier": {t: {"n": len(rs), "hours": round(sum(r["duration"] for r in rs) / 3600, 3), "est_wer": round(est(rs), 4)}
                                        for t in sorted({r.get("tier") for r in acc if r.get("tier")}) for rs in [[r for r in acc if r.get("tier") == t]]},
                            "coverage_note": (f"{np.mean([r['agreement_cer'] > 0.20 for r in acc]):.0%} of accepted clips have agreement_cer above 0.20, "
                                              f"where the calibration has only {sum(p['agreement_cer'] > 0.20 for p in pts)} points")}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    write_md(res)
    chart(pts, iso)
    print((OUT / "results.md").read_text())


def write_md(res):
    L = ["# Calibration: does agreement predict accuracy?", "",
         f"{res['n_clips']} FLEURS test clips (7 Indian languages, no digits), each clean and mixed with background noise cut "
         "from our own calls at 10, 5 and 0 dB SNR: "
         f"{res['n_points']} points. Writer = IndicConformer (RNNT), checker = MMS, as in the pipeline's tier 1. "
         "`agreement_cer` = CER between the writer's and the checker's text (the pipeline's own call). "
         "WER = the writer's word error rate against the human reference. Generated by `experiments/calibration.py`.", "",
         "## Rank correlation (does lower disagreement mean fewer errors?)", "",
         "| condition | points | writer WER | median agreement_cer | Spearman ρ |", "|---|---:|---:|---:|---:|"]
    for c, v in res["spearman"].items():
        L.append(f"| {c} | {v['n']} | {v['writer_wer']:.1%} | {v['median_agreement_cer']:.3f} | {v['rho']:.2f} |")
    L += ["", "## Writer WER by agreement band (all conditions)", "",
          "| agreement_cer | points | writer WER | 95% CI | clips with WER ≤ 20% |", "|---|---:|---:|---|---:|"]
    for b in res["bands"]:
        L.append(f"| {b['band']} | {b['n']} | {b['wer']:.1%} | {b['ci'][0]:.1%}–{b['ci'][1]:.1%} | {b['share_wer_le_20']:.0%} |")
    L += ["", "## If agreement alone were the accept rule", "",
          "| accept if agreement_cer ≤ | kept | WER kept | WER dropped |", "|---:|---:|---:|---:|"]
    for t in res["thresholds"]:
        f = lambda x: f"{x:.1%}" if x is not None else "–"  # noqa: E731
        L.append(f"| {t['t']:.2f} | {t['kept']:.0%} | {f(t['wer_kept'])} | {f(t['wer_dropped'])} |")
    L += ["", "## Per language", "", "| lang | points | ρ | WER at ≤ 0.10 (n) | WER at 0.10–0.25 (n) | WER above 0.25 (n) |", "|---|---:|---:|---|---|---|"]
    f2 = lambda w, n: f"{w:.1%} ({n})" if w is not None else f"– ({n})"  # noqa: E731
    for l, v in res["by_lang"].items():
        L.append(f"| {l} | {v['n']} | {v['rho']:.2f} | {f2(v['wer_le_10'], v['n_le_10'])} | {f2(v['wer_10_25'], v['n_10_25'])} | {f2(v['wer_gt_25'], v['n_gt_25'])} |")
    ra = res["real_accepted"]
    L += ["", "## Applied to our accepted clips (estimate)", "",
          "An isotonic (monotone) fit of WER on agreement_cer, applied to every accepted clip of the real corpus, "
          "weighted by words. A rough estimate with errors in both directions: read speech makes it optimistic, while colloquial "
          "spelling variants on calls inflate native-script disagreement and make it pessimistic. The blind human audit is the real measurement.", "",
          f"* All accepted: {ra['n']} clips, {ra['hours']} h, **estimated WER {ra['est_wer']:.1%}**. {ra['coverage_note']}.", ""]
    if ra["by_tier"]:
        L += ["| tier | clips | hours | estimated WER |", "|---|---:|---:|---:|"]
        L += [f"| {t} | {v['n']} | {v['hours']} | {v['est_wer']:.1%} |" for t, v in ra["by_tier"].items()]
        L.append("")
    L += ["| lang | accepted clips | estimated WER |", "|---|---:|---:|"]
    L += [f"| {l} | {v['n']} | {v['est_wer']:.1%} |" for l, v in ra["by_lang"].items()]
    L += ["", "Isotonic map (agreement_cer → expected WER): " + ", ".join(f"{k} → {v:.1%}" for k, v in res["isotonic"].items())]
    (OUT / "results.md").write_text("\n".join(L) + "\n")


def chart(pts, iso):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    col = {"clean": "#9aa5a2", "snr10": "#4f8a83", "snr5": "#2c6b64", "snr0": "#123f3b"}
    for c in ["clean", "snr10", "snr5", "snr0"]:
        ps = [p for p in pts if p["cond"] == c]
        ax.scatter([min(p["agreement_cer"], 1) for p in ps], [min(p["wer"], 1.2) for p in ps], s=7, alpha=.45, color=col[c], label=c)
    g = np.linspace(0, 1, 200)
    ax.plot(g, iso.predict(g), color="#b0402c", lw=2.2, label="expected WER (isotonic fit)")
    for x, lab in [(0.10, "gold | silver"), (0.30, "silver | bronze")]:      # decide.tiers
        ax.axvline(x, color="#888", lw=0.8, ls="--")
        ax.text(x + 0.008, 1.13, lab, fontsize=7.5, color="#555")
    ax.set_xlabel("disagreement between writer and checker (agreement_cer)")
    ax.set_ylabel("writer's true WER vs human reference")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.2)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("FLEURS + noise from our calls: disagreement predicts error", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "agreement_vs_wer.png", dpi=160)


if __name__ == "__main__":
    {"decode": decode, "analyse": analyse}[sys.argv[1]]()
