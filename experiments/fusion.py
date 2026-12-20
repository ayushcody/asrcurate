"""Can combining models beat the writer alone? Hypothesis fusion on FLEURS (human references).

Only models whose output may be used as training text vote (IndicConformer, MMS, Whisper, Qwen;
Indic-Transcribe is excluded for licence reasons). Three systems are compared with the writer:
  * MBR selection: per clip, the hypothesis with the lowest mean CER to the others;
  * ROVER-style word voting: align each hypothesis to the writer's words (edit distance), take a
    strict majority per slot, the writer breaks ties; an inserted word needs a strict majority;
  * an oracle that picks the best hypothesis per clip using the reference (an upper bound only).
Scored like experiments/fleurs_benchmark.py: pipeline normalisation, clips without digits.

    python experiments/fusion.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from asrcurate.textnorm import cer, normalize  # noqa: E402

INDIC = ["bn", "gu", "hi", "kn", "mr", "ta", "te"]
OUT = ROOT / "experiments/fusion"


def hyps(model):
    return {json.loads(l)["segment_id"]: json.loads(l).get("text") or ""
            for l in open(ROOT / f"experiments/fleurs/hyps_{model}.jsonl", encoding="utf-8")}


def align(a, b):
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0], D[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, slot, ins = n, m, [None] * n, [[] for _ in range(n + 1)]
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            slot[i - 1] = b[j - 1]; i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            slot[i - 1] = ""; i -= 1
        else:
            ins[i].append(b[j - 1]); j -= 1
    return slot, ins


def rover(writer, others):
    w = writer.split()
    if not w or not others:
        return writer
    al = [align(w, o.split()) for o in others]
    nv, out = 1 + len(others), []
    for i in range(len(w) + 1):
        for x, k in Counter(x for _, ins in al for x in set(ins[i])).items():
            if k > nv / 2:
                out.append(x)
        if i == len(w):
            break
        top, k = Counter([w[i]] + [s[i] for s, _ in al]).most_common(1)[0]
        cand = top if k > nv / 2 else w[i]
        if cand:
            out.append(cand)
    return " ".join(out)


def mbr(hs):
    if len(hs) < 3:
        return hs[0]
    return hs[min(range(len(hs)), key=lambda i: (np.mean([cer(hs[i], hs[j]) for j in range(len(hs)) if j != i]), i))]


def main():
    H = {m: hyps(m) for m in ["indicconformer", "mms", "whisper", "qwen"]}
    rows = []
    for lang in INDIC:
        for name, ref in json.load(open(ROOT / f"data/bench/fleurs/{lang}/refs.json", encoding="utf-8")).items():
            sid = f"fleurs_{lang}_{Path(name).stem}"
            if any(c.isdigit() for c in ref["norm"]) or sid not in H["indicconformer"]:
                continue
            w = H["indicconformer"][sid]
            hs = {"w": w, "mms": H["mms"].get(sid, ""), "whisper": H["whisper"].get(sid, "")}
            if sid in H["qwen"]:
                hs["qwen"] = H["qwen"][sid]
            n = {k: normalize(v) for k, v in hs.items()}
            r = normalize(ref["norm"])
            out = {"writer (IndicConformer)": w,
                   "MBR selection (all)": mbr(list(hs.values())),
                   "ROVER writer+MMS+Whisper(+Qwen)": rover(n["w"], [v for k, v in n.items() if k != "w"]),
                   "ROVER writer+MMS+Qwen (hi only)": rover(n["w"], [n[k] for k in ("mms", "qwen") if k in n]),
                   "oracle best of hypotheses": min(hs.values(), key=lambda t: jiwer.wer(r, normalize(t) or "<e>"))}
            rows.append((lang, r, out))
    systems = list(rows[0][2])
    res = {}
    for lang in INDIC + ["pooled"]:
        rs = [x for x in rows if lang == "pooled" or x[0] == lang]
        res[lang] = {"n": len(rs), **{s: round(jiwer.wer([x[1] for x in rs], [normalize(x[2][s]) or "" for x in rs]), 4) for s in systems}}
    rng = np.random.default_rng(0)
    def errs(s):
        e, t = [], []
        for _, r, so in rows:
            m = jiwer.process_words(r, normalize(so[s]) or "<e>")
            e.append(m.substitutions + m.deletions + m.insertions); t.append(len(r.split()))
        return np.array(e), np.array(t)
    ew, tw = errs(systems[0])
    res["paired_bootstrap_vs_writer"] = {}
    for s in systems[1:]:
        es, _ = errs(s)
        d = [(es[ix].sum() - ew[ix].sum()) / tw[ix].sum() for ix in (rng.integers(0, len(rows), len(rows)) for _ in range(2000))]
        res["paired_bootstrap_vs_writer"][s] = {"diff": round(float(np.mean(d)), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    L = ["# Hypothesis fusion vs the writer alone (FLEURS, WER)", "", "Generated by `experiments/fusion.py`. Lower is better.", "",
         "| lang | n | " + " | ".join(systems) + " |", "|---|---:|" + "---:|" * len(systems)]
    for lang in INDIC + ["pooled"]:
        L.append(f"| {lang} | {res[lang]['n']} | " + " | ".join(f"{res[lang][s]:.1%}" for s in systems) + " |")
    L += ["", "Pooled change vs the writer (paired bootstrap, 2,000 resamples):", ""]
    L += [f"* {s}: {v['diff']:+.1%} (95% CI {v['ci95'][0]:+.1%} to {v['ci95'][1]:+.1%})" for s, v in res["paired_bootstrap_vs_writer"].items()]
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print((OUT / "results.md").read_text())


if __name__ == "__main__":
    main()
