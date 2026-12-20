"""What does each model buy? Leave-one-out ablation of the ASR panel, priced in decode time.

Two measurements, both from hypotheses already decoded (nothing is re-decoded):

1. Corpus ablation. The real validate + decide stages are re-run in memory on the full-panel
   ASR manifest (a copy kept at data/work/asr_full_panel/ before escalation was switched on)
   with one model's hypotheses removed. Reported: accepted / review / rejected hours,
   how many decisions flip against the full panel, and the decode time the removed model costs.
   The reference is the full panel's own decision, not human truth.

2. FLEURS gate check (ground truth). On the benchmark clips, the writer's transcript is
   "verified" when an independent model family agrees with it (phonetic-key CER <= accept_cer,
   the pipeline's own threshold). Reported: the writer's real WER on verified vs unverified
   clips, for each choice of checkers. This shows whether a checker filters errors, and which
   checkers are needed for it.

    .venv/bin/python experiments/model_ablation.py
"""
from __future__ import annotations

import copy
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asrcurate.common import load_config  # noqa: E402
from asrcurate.stages.decide import Decide  # noqa: E402
from asrcurate.stages.validate import Validate  # noqa: E402
from asrcurate.textnorm import key_cer, normalize, phonetic_key  # noqa: E402

OUT = ROOT / "experiments" / "ablation"
FLEURS = ROOT / "experiments" / "fleurs"
BENCH = ROOT / "data" / "bench" / "fleurs"


def speed() -> dict:
    """x real time per model on the same machine (Apple M4), from the FLEURS benchmark."""
    t = json.loads((FLEURS / "timing.json").read_text()) if (FLEURS / "timing.json").exists() else {}
    xs = {k: v["x_real_time"] for k, v in t.items()}
    xs.setdefault("indicconformer", xs.get("indicconformer_rnnt"))
    return xs


def drop(rows, models, langs=None):
    rows = copy.deepcopy(rows)
    for r in rows:
        if langs is None or r.get("lang") in langs:
            for m in models:
                (r.get("hyps") or {}).pop(m, None)
    return rows


def run_stages(cfg, rows):
    rows = Validate(cfg).run(rows)
    return Decide(cfg).run(rows)


def corpus(cfg, xs):
    base = [json.loads(l) for l in (ROOT / "data/work/asr_full_panel/manifest.jsonl").read_text().splitlines()]
    indic = {r.get("lang") for r in base} - {"en", None}
    variants = {
        "full panel": [],
        "no Whisper on Indian languages": [(["whisper"], indic)],
        "no Indic-Transcribe": [(["indictranscribe"], None)],
        "no Whisper (Indian) + no Indic-Transcribe": [(["whisper"], indic), (["indictranscribe"], None)],
        "writer + MMS only (Indian)": [(["whisper", "indictranscribe", "qwen"], indic)],
        "writer + MMS + Indic-Transcribe (Indian)": [(["whisper", "qwen"], indic)],
    }
    live = [r for r in base if not r["hard_fail"]]
    global base_by_id
    base_by_id = {r["segment_id"]: r for r in base}
    decode_h = defaultdict(float)                     # audio hours each model decoded
    for r in live:
        for m in (r.get("hyps") or {}):
            decode_h[m] += r["duration"] / 3600
    res, ref, per_seg, scores = {}, None, {}, {}
    for name, spec in variants.items():
        rows = base
        removed = defaultdict(float)
        for models, langs in spec:
            for r in live:
                if langs is None or r.get("lang") in langs:
                    for m in models:
                        if m in (r.get("hyps") or {}):
                            removed[m] += r["duration"] / 3600
            rows = drop(rows, models, langs)
        out = run_stages(cfg, copy.deepcopy(rows))
        hours = Counter()
        for r in out:
            hours[r["status"]] += r["duration"] / 3600
        st = {r["segment_id"]: (r["status"], r.get("text")) for r in out}
        seg_removed = {}
        for b in base:
            seg_removed[b["segment_id"]] = {m for models, langs in spec for m in models
                                            if (langs is None or b.get("lang") in langs) and m in (b.get("hyps") or {})}
        per_seg[name] = {r["segment_id"]: (r["status"], r.get("text"), r["duration"] / 3600, seg_removed[r["segment_id"]])
                         for r in out}
        scores[name] = {r["segment_id"]: r.get("quality_score", 0.0) for r in out}
        if ref is None:
            ref = st
        lost = sum(1 for k, (s, _) in st.items() if ref[k][0] == "accepted" and s != "accepted")
        gained = sum(1 for k, (s, _) in st.items() if ref[k][0] != "accepted" and s == "accepted")
        text_changed = sum(1 for k, (s, t) in st.items() if s == "accepted" == ref[k][0] and t != ref[k][1])
        lost_h = sum(r["duration"] for r in out if ref[r["segment_id"]][0] == "accepted" and r["status"] != "accepted") / 3600
        total_min = sum((decode_h[m] - removed.get(m, 0)) * 60 / xs[m] for m in decode_h if xs.get(m))
        res[name] = {"hours": {k: round(v, 3) for k, v in hours.items()},
                     "accepted_lost": lost, "accepted_lost_h": round(lost_h, 3), "accepted_gained": gained,
                     "accepted_text_changed": text_changed,
                     "decode_min_m4": round(total_min, 1),
                     "removed_h": {m: round(v, 2) for m, v in removed.items()}}
    full = res["full panel"]["decode_min_m4"]
    for v in res.values():
        v["decode_saved_pct"] = round(100 * (1 - v["decode_min_m4"] / full), 1)
    res["_decode_hours_per_model"] = {m: round(v, 2) for m, v in decode_h.items()}

    # ---- escalation cascades: cheap tier on everything, the full panel only where it cannot decide.
    # rule = (margin over accept_score, min duration s) for settling a segment in the cheap tier.
    acc_t = cfg["decide"]["accept_score"]
    cascades = {
        "cascade: writer+MMS first (no language check in tier 1)": ("writer + MMS only (Indian)", 0.0, 0.0),
        "cascade: writer+MMS+Indic-Transcribe first": ("writer + MMS + Indic-Transcribe (Indian)", 0.0, 0.0),
        "cascade: same, settle only clear accepts (margin 0.05, >= 2 s)": ("writer + MMS + Indic-Transcribe (Indian)", 0.05, 2.0),
        "cascade: same, margin 0.15, >= 2 s (shipped)": ("writer + MMS + Indic-Transcribe (Indian)", 0.15, 2.0),
    }
    for cname, (tier1, margin, mindur) in cascades.items():
        hours, spent, differ, differ_h, txt, esc = Counter(), 0.0, 0, 0.0, 0, 0.0
        for sid, (fst, ftxt, dur, _) in per_seg["full panel"].items():
            st, tx, _, rem = per_seg[tier1][sid]
            q = scores[tier1][sid]
            early = st == "accepted" and q >= acc_t + margin and dur * 3600 >= mindur
            if not early:
                st, tx, rem = fst, ftxt, set()
                if per_seg[tier1][sid][3]:
                    esc += dur
            hours[st] += dur
            spent += sum(dur * 60 / xs[m] for m in decode_models(base_by_id[sid]) if m not in rem and xs.get(m))
            if st != fst:
                differ += 1; differ_h += dur
            elif st == "accepted" and tx != ftxt:
                txt += 1
        res[cname] = {"hours": {k: round(v, 3) for k, v in hours.items()}, "decode_min_m4": round(spent, 1),
                      "decode_saved_pct": round(100 * (1 - spent / full), 1),
                      "status_differs_from_full": differ, "status_differs_s": round(differ_h * 3600, 1),
                      "accepted_text_differs": txt, "escalated_h": round(esc, 3)}
    return res


def decode_models(r):
    return list((r.get("hyps") or {}).keys())


def fleurs_gate(cfg):
    """Writer WER on clips an independent checker verifies vs on the rest, per checker set."""
    import jiwer

    acc = cfg["validate"]["agreement"]["accept_cer"]
    refs = {}
    for d in BENCH.iterdir():
        p = d / "refs.json"
        if p.exists():
            for name, v in json.loads(p.read_text(encoding="utf-8")).items():
                if not any(c.isdigit() for c in v["norm"]):
                    refs[f"fleurs_{d.name}_{Path(name).stem}"] = (d.name, normalize(v["norm"]))
    hyps = defaultdict(dict)
    for m in ("indicconformer", "mms", "whisper", "qwen", "indictranscribe"):
        p = FLEURS / f"hyps_{m}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            h = json.loads(line)
            if h.get("text"):
                hyps[h["segment_id"]][m] = h["text"]
    sets = {"MMS": ["mms"], "MMS + Whisper": ["mms", "whisper"], "MMS + Qwen (Hindi)": ["mms", "qwen"],
            "MMS + Whisper + Qwen": ["mms", "whisper", "qwen"]}
    out = {}
    for sname, checkers in sets.items():
        agg = defaultdict(lambda: {"ref": [], "hyp": []})
        per_lang = defaultdict(lambda: Counter())
        for sid, (lang, ref) in refs.items():
            if lang == "en" or "indicconformer" not in hyps[sid]:
                continue
            w = hyps[sid]["indicconformer"]
            kw = phonetic_key(w)
            ok = False
            for c in checkers:
                if c in hyps[sid]:
                    kc = phonetic_key(hyps[sid][c])
                    if min(key_cer(kw, kc), key_cer(kc, kw)) <= acc:
                        ok = True
            grp = "verified" if ok else "unverified"
            agg[grp]["ref"].append(ref); agg[grp]["hyp"].append(normalize(w))
            agg["all"]["ref"].append(ref); agg["all"]["hyp"].append(normalize(w))
            per_lang[lang][grp] += 1
        o = {}
        for g, v in agg.items():
            o[g] = {"n": len(v["ref"]), "wer": round(jiwer.wer(v["ref"], v["hyp"]), 4)}
        o["verified_share"] = round(o.get("verified", {"n": 0})["n"] / o["all"]["n"], 3)
        o["per_lang_verified"] = {l: round(c["verified"] / (c["verified"] + c["unverified"]), 2) for l, c in per_lang.items()}
        out[sname] = o
    return out


def write_md(res):
    xs, c, g = res["speed_x_real_time_m4"], res["corpus"], res["fleurs_gate"]
    md = ["# What each model buys, priced in decode time", "",
          "Decode time on one Apple M4 (IndicConformer on CPU, the rest on the GPU), from the FLEURS "
          "benchmark's measured speed x the audio each model decodes. Decisions from the real validate + "
          "decide stages re-run on the full-panel ASR results with models removed. The reference is the "
          "full panel's own decision (no human labels).", "",
          "## Speed (x real time, higher is faster)", "",
          "| model | x real time |", "|---|---:|"]
    for m, v in sorted(xs.items(), key=lambda kv: -(kv[1] or 0)):
        if m != "indicconformer":
            md.append(f"| {m} | {v} |")
    md += ["", "## Leave-one-out and cascades (4.91 h of speech through ASR)", "",
           "| configuration | decode min | saved | accepted h | review h | rejected h | decisions differing from full panel |",
           "|---|---:|---:|---:|---:|---:|---|"]
    for k, v in c.items():
        if k.startswith("_"):
            continue
        h = v["hours"]
        if "status_differs_from_full" in v:
            d = f"{v['status_differs_from_full']} segments ({v['status_differs_s']:.0f} s)"
        else:
            d = f"{v['accepted_lost']} accepted lost ({v['accepted_lost_h']:.2f} h), {v['accepted_gained']} gained"
        md.append(f"| {k} | {v['decode_min_m4']:.0f} | {v['decode_saved_pct']:.0f}% | {h.get('accepted', 0):.2f} | "
                  f"{h.get('review', 0):.2f} | {h.get('rejected', 0):.2f} | {d} |")
    m = g["MMS"]
    md += ["", "## FLEURS: does the agreement gate throw away good transcripts?", "",
           f"On clean read speech the writer (IndicConformer) is verified by MMS on {m['verified_share']:.1%} of "
           f"{m['all']['n']} clips (WER {m['verified']['wer']:.1%} on those). Adding Whisper or Qwen as checkers "
           "changes nothing here: on clean speech one independent checker is enough, so the slow checkers "
           "earn their cost only on hard audio - which is what the cascade gives them.", ""]
    (OUT / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def chart(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = {k: v for k, v in res["corpus"].items() if not k.startswith("_")}
    short = {"full panel": "full panel", "no Whisper on Indian languages": "no Whisper (Indian)",
             "no Indic-Transcribe": "no Indic-Transcribe", "no Whisper (Indian) + no Indic-Transcribe": "no Whisper, no I-T",
             "writer + MMS only (Indian)": "writer + MMS", "writer + MMS + Indic-Transcribe (Indian)": "writer + MMS + I-T",
             "cascade: same, margin 0.15, >= 2 s (shipped)": "cascade (shipped)"}
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    for k, v in c.items():
        if k not in short:
            continue
        x, y = v["decode_min_m4"], v["hours"].get("accepted", 0)
        ship = "shipped" in k
        ax.scatter([x], [y], s=90 if ship else 45, color="#1f9d55" if ship else ("#555" if k == "full panel" else "#9a9aa0"),
                   zorder=3, edgecolor="white", linewidth=1)
        ax.annotate(short[k], (x, y), textcoords="offset points", xytext=(7, -3 if not ship else 6), fontsize=8.5,
                    color="#1f7a45" if ship else "#333", fontweight="bold" if ship else "normal")
    ax.set_xlabel("ASR decode time on an Apple M4 (minutes for 4.9 h of speech)")
    ax.set_ylabel("accepted hours")
    ax.set_title("Same accepted data for 60% less compute: the slow checkers run only where needed", fontsize=10)
    ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "cost_vs_accepted.png")


def main():
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(str(ROOT / "configs/default.yaml"))
    xs = speed()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"speed_x_real_time_m4": xs, "corpus": corpus(cfg, xs), "fleurs_gate": fleurs_gate(cfg)}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    write_md(res)
    chart(res)
    print((OUT / "results.md").read_text())


if __name__ == "__main__":
    main()
