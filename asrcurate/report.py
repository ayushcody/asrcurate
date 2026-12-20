"""Build the run report: where every second of input audio went, and why.

`python -m asrcurate.report --config configs/default.yaml` reads the decide-stage
manifest and the stage metadata, and writes data/output/report/{report.md, *.png}.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .common import load_config, read_jsonl  # noqa: E402
from .textnorm import cer  # noqa: E402

STATUS_COLORS = {"accepted": "#2a9d8f", "review": "#e9c46a", "filler": "#8e7cc3", "rejected": "#c8553d"}
MODEL_COLORS = {"mms": "#257de0", "indicconformer": "#00b894", "whisper": "#f47230", "qwen": "#6a4ce2",
                "indictranscribe": "#d6409f"}


MERMAID = """```mermaid
flowchart LR
  A[Raw recordings<br/>WAV, mono or stereo] --> B[Ingest<br/>16 kHz, stereo split]
  B --> C[Segment<br/>Silero VAD + ECAPA speakers]
  C -- under 1 s --> X1([too short])
  C --> D[Quality<br/>DNSMOS, SNR, clipping]
  D -- distorted --> R([Rejected])
  D --> E[Language ID<br/>MMS-LID + VoxLingua + speaker prior]
  E --> F{Route by language}
  F -- 22 Indian languages --> G1[IndicConformer writes]
  F -- English --> G2[Qwen3-ASR writes]
  G1 & G2 --> H[Checkers: MMS, Whisper,<br/>Indic-Transcribe, Qwen on Hindi]
  H --> V[Validate<br/>script, loops, rate, CTC alignment, agreement]
  V -- hard fail --> R
  V --> K[Decide<br/>score, chance gate, families, human labels]
  K -- uncertain --> Q([Review: a person decides])
  K -- low confidence --> R
  K --> FL[Fillers<br/>haan, accha, hmm...]
  X1 -. quick IndicConformer pass .-> FL
  R -. filler-only .-> FL
  Q -. filler-only .-> FL
  FL --> FF([fillers/ kept apart])
  FL --> X[Export<br/>speaker-disjoint splits, one folder per language]
```"""


def hours(rows):
    return sum(r["duration"] for r in rows) / 3600


def build(cfg_path: str) -> Path:
    cfg = load_config(cfg_path)
    work, out = cfg.p("work_dir"), cfg.p("output_dir") / "report"
    out.mkdir(parents=True, exist_ok=True)
    last = work / "fillers" / "manifest.jsonl"
    rows = read_jsonl(last if last.exists() else work / "decide" / "manifest.jsonl")
    sources = read_jsonl(work / "ingest" / "manifest.jsonl")
    metas = {d.name: json.loads((d / "_meta.json").read_text()) for d in work.iterdir() if (d / "_meta.json").exists()}

    raw_h = sum(s["orig_duration"] for s in {s["source_file"]: s for s in sources}.values()) / 3600
    chan_h = sum(s["duration"] for s in sources) / 3600
    seg_h = hours([r for r in rows if r["hard_fail"] != "no_speech"])
    by_status = {s: [r for r in rows if r["status"] == s] for s in STATUS_COLORS}

    # ---- funnel by stage at which a segment was dropped
    stage_of = lambda r: r.get("fail_stage") or ("validate" if r.get("checks_failed") else "decide")  # noqa: E731
    rej_stage = defaultdict(float)
    for r in by_status["rejected"]:
        rej_stage[stage_of(r)] += r["duration"] / 3600
    reasons = Counter()
    reason_h = defaultdict(float)
    for r in by_status["rejected"]:
        for x in r["decision_reasons"][:1]:  # primary reason
            reasons[x] += 1
            reason_h[x] += r["duration"] / 3600
    review_reasons = Counter(x for r in by_status["review"] for x in r["decision_reasons"])

    # ---- per language
    lang_rows = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if r.get("lang"):
            lang_rows[r["lang"]][r["status"]] += r["duration"] / 3600

    # ---- charts
    _bar_lang(lang_rows, out / "hours_by_language.png")
    _hist(rows, "agreement", "Cross-model agreement: phonetic-key CER (chance level >= 0.6)", out / "agreement.png", (0, 1))
    _hist(rows, "quality_score", "Decision score", out / "quality_score.png", (0, 1))
    _hist(rows, "dnsmos_ovrl", "DNSMOS P.835 OVRL", out / "dnsmos.png", (1, 4.5))
    _hist(rows, "ctc_whisper", "MMS CTC support for Whisper's text (log-lik per char)", out / "ctc_whisper.png", (-8, 0))

    md = [f"# Curation report — {cfg['run']['name']}", ""]
    md += ["## Funnel", "", "| Step | Hours | Share of input |", "|---|---:|---:|",
           f"| Input recordings | {raw_h:.2f} | 100% |",
           f"| After stereo split (speaker channels) | {chan_h:.2f} | — |",
           f"| Speech segments (VAD + diarization) | {seg_h:.2f} | {seg_h / raw_h:.0%} |"]
    for st in ("segment", "quality", "validate", "decide"):
        md.append(f"| − rejected at {st} | {rej_stage.get(st, 0):.2f} | {rej_stage.get(st, 0) / raw_h:.1%} |")
    for s in ("accepted", "review"):
        md.append(f"| **{s}** | **{hours(by_status[s]):.2f}** | **{hours(by_status[s]) / raw_h:.1%}** |")
    fl = by_status["filler"]
    md.append(f"| **filler / backchannel**, kept separately | **{hours(fl):.2f}** | **{hours(fl) / raw_h:.1%}** |")
    md += ["", f"Segments: {len(rows)} total — " + ", ".join(f"{s} {len(v)}" for s, v in by_status.items()), ""]

    from .pipeline_view import build as pipeline_page
    pipeline_page(cfg, rows, out)
    md += ["## The pipeline", "",
           "Interactive version with a language selector: [pipeline.html](pipeline.html).", "", MERMAID, "",
           "Which model writes and which checks, per language (% = FLEURS word error rate):", "",
           "![](pipeline_routing.png)", ""]
    md += _panel(rows, out, cfg['asr'].get('families') or [])
    md += ["## Hours by language and decision", "", "![](hours_by_language.png)", "",
           "| Language | Accepted h | Review h | Filler h | Rejected h |", "|---|---:|---:|---:|---:|"]
    for lang, d in sorted(lang_rows.items(), key=lambda kv: -sum(kv[1].values())):
        md.append(f"| {lang} | {d['accepted']:.2f} | {d['review']:.2f} | {d['filler']:.2f} | {d['rejected']:.2f} |")
    tiers = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if r.get("quality_tier"):
            tiers[r["quality_tier"]][r["status"]] += r["duration"] / 3600
    md += ["", "## Acoustic quality tier vs decision (hours)", "",
           "Noisy audio is kept when its transcript verifies; the tier is exported so training can weight or filter it.",
           "", "| Tier | Accepted | Review | Rejected |", "|---|---:|---:|---:|"]
    for t in ("clean", "moderate", "noisy"):
        d = tiers.get(t, {})
        md.append(f"| {t} | {d.get('accepted', 0):.2f} | {d.get('review', 0):.2f} | {d.get('rejected', 0):.2f} |")
    acc = [r for r in rows if r["status"] == "accepted" and r.get("tier")]
    if acc:
        cal_path = Path(__file__).resolve().parents[1] / "experiments/calibration/results.json"
        est = json.loads(cal_path.read_text())["real_accepted"]["by_tier"] if cal_path.exists() else {}
        md += ["", "## Accepted set by transcript tier", "",
               "Graded by native-script CER to the closest independent checker (`decide.tiers`). Expected WER comes from "
               "`experiments/calibration.py` (FLEURS with noise from these calls), a rough estimate until the blind audit.",
               "", "| Tier | Segments | Hours | Expected WER |", "|---|---:|---:|---:|"]
        for t in ("human", "gold", "silver", "bronze"):
            rs = [r for r in acc if r["tier"] == t]
            if rs:
                e = est.get(t, {}).get("est_wer")
                md.append(f"| {t} | {len(rs)} | {sum(r['duration'] for r in rs) / 3600:.2f} | {f'~{e:.0%}' if e is not None else '–'} |")
    md += ["", "## Why segments were rejected (primary reason)", "", "| Reason | Segments | Hours |", "|---|---:|---:|"]
    for k, n in reasons.most_common():
        md.append(f"| {k} | {n} | {reason_h[k]:.2f} |")
    md += ["", "## Why segments went to review", "", "| Reason | Segments |", "|---|---:|"]
    for k, n in review_reasons.most_common():
        md.append(f"| {k} | {n} |")
    md += ["", "## Signal distributions", "", "![](agreement.png)", "![](ctc_whisper.png)", "![](dnsmos.png)",
           "![](quality_score.png)", "", "## Examples", ""]
    md += _examples(rows)
    md += ["", "## Stage runs", "", "| Stage | Rows | Seconds | Config hash | Notes |", "|---|---:|---:|---|---|"]
    for name in ("ingest", "segment", "quality", "lid", "asr", "validate", "decide", "fillers", "export"):
        m = metas.get(name)
        if m:
            note = ", ".join(f"{k}={v}" for k, v in m.items() if k in ("diarization_backend", "models", "device", "score_model"))
            md.append(f"| {name} | {m['rows']} | {m['seconds']} | `{m['config_hash']}` | {note} |")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    return out / "report.md"


def _panel(rows, out, families=()):
    """Model leaderboard without ground truth: for every segment, each model's mean native CER
    to the other panel models (lower = closer to what the rest heard), the MMS CTC support of
    its text (MMS scoring itself is excluded), and how often its text became the transcript."""
    stats = defaultdict(lambda: defaultdict(lambda: {"dist": [], "ctc": [], "chosen": 0, "n": 0}))
    fam = {m: f"family{i}" for i, group in enumerate(families) for m in group}
    for r in rows:
        hyps = {k: h for k, h in (r.get("hyps") or {}).items() if (h.get("text") or "").strip()}
        if r["hard_fail"] or len(hyps) < 2:
            continue
        for m, h in hyps.items():
            st = stats[r["lang"]][m]
            st["n"] += 1
            indep = [o["text"] for k, o in hyps.items() if fam.get(k, k) != fam.get(m, m)]
            if indep:  # distance to independent models only: a family member would flatter it
                st["dist"].append(np.mean([cer(h["text"], t) for t in indep]))
            if m != "mms" and h.get("ctc_score") is not None:
                st["ctc"].append(h["ctc_score"])
            st["chosen"] += r.get("text_source") == m
    if not stats:
        return []
    langs = sorted(stats, key=lambda l: -sum(v["n"] for v in stats[l].values()))[:6]
    models = [m for m in MODEL_COLORS if any(m in stats[l] for l in langs)]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        v = [np.median(stats[l][m]["dist"]) if stats[l].get(m, {}).get("dist") else np.nan for l in langs]
        ax.bar(np.arange(len(langs)) + i * w - 0.4 + w / 2, v, w * 0.92, color=MODEL_COLORS[m], label=m)
    ax.set_xticks(range(len(langs)), langs)
    ax.set_ylabel("median CER to the rest of the panel")
    ax.legend(frameon=False, fontsize=8, ncol=len(models))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "asr_panel.png", dpi=150)
    plt.close(fig)
    md = ["## ASR panel: which model each language trusts", "",
          "Every segment is transcribed by every model that supports its language. Without ground truth, "
          "a model is judged by how close it sits to the rest of the panel, how well the acoustic model "
          "(MMS CTC) supports its words, and how often its text is chosen as the transcript. Distances skip "
          "models of the same family (`asr.families`), which would flatter each other. Checker-only "
          "models (`asr.checker_only`, e.g. Indic-Transcribe for licence reasons) vote but are never chosen.", "",
          "![](asr_panel.png)", "",
          "| Language | Model | Segments | Median CER to panel | Median CTC support | Chosen as transcript |",
          "|---|---|---:|---:|---:|---:|"]
    for l in langs:
        for m in models:
            st = stats[l].get(m)
            if not st or not st["n"]:
                continue
            ctc = f"{np.median(st['ctc']):.2f}" if st["ctc"] else "—"
            md.append(f"| {l} | {m} | {st['n']} | {np.median(st['dist']):.3f} | {ctc} | {st['chosen'] / st['n']:.0%} |")
    return md + [""]


def _examples(rows, k=4):
    md = []
    groups = [("Accepted", [r for r in rows if r["status"] == "accepted"]),
              ("Rejected: hallucination / repetition", [r for r in rows if r["status"] == "rejected" and any(
                  x in ("repeated_ngrams", "repeated_words", "whisper_repetition", "gibberish_token",
                        "stock_hallucination_phrase") for x in r["decision_reasons"])]),
              ("Rejected: wrong script", [r for r in rows if r["status"] == "rejected" and any(
                  x.startswith("wrong_script") for x in r["decision_reasons"])]),
              ("Review", [r for r in rows if r["status"] == "review"])]
    for title, rs in groups:
        if not rs:
            continue
        md += [f"**{title}**", "", "| Segment | Lang | Reasons | Chosen text | Other model |", "|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: r["segment_id"])[:: max(1, len(rs) // k)][:k]:
            hyps = r.get("hyps") or {}
            other = next((h.get("text", "") for key, h in hyps.items() if key != r.get("text_source")), "")
            esc = lambda s: (s or "").replace("|", "/")[:90]  # noqa: E731
            md.append(f"| `{r['segment_id']}` | {r.get('lang')} | {', '.join(r['decision_reasons'][:3])} | "
                      f"{esc(r.get('text'))} | {esc(other)} |")
        md.append("")
    return md


def _bar_lang(lang_rows, path):
    langs = sorted(lang_rows, key=lambda l: -sum(lang_rows[l].values()))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    left = np.zeros(len(langs))
    for s, c in STATUS_COLORS.items():
        v = np.array([lang_rows[l][s] for l in langs])
        ax.barh(langs, v, left=left, color=c, label=s)
        left += v
    ax.invert_yaxis()
    ax.set_xlabel("hours")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _hist(rows, key, title, path, rng):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bins = np.linspace(*rng, 41)
    for s, c in STATUS_COLORS.items():
        v = [r[key] for r in rows if r["status"] == s and r.get(key) is not None]
        if v:
            ax.hist(np.clip(v, *rng), bins=bins, color=c, alpha=0.75, label=f"{s} ({len(v)})")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    print(build(ap.parse_args().config))
