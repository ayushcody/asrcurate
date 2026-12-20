"""Score the human audit: the one ground-truth error rate for the pipeline.

Input : labels exported by the audit page (tools/review_page.py --mode audit) and the frozen sample
        data/output/review/audit_sample.json (true status, shown text, model hyps at sampling time;
        falls back to data/work/decide/manifest.jsonl for ids missing there).
Output: printed + data/output/review/audit_results.{json,md}
  * precision of `accepted` (correct + minor = usable) with Wilson 95% interval, overall and per language,
    plus the strict rate (correct only) and a population-reweighted overall estimate
  * human-measured CER of the chosen transcript vs the corrected text
  * ground-truth model leaderboard: CER of every model's hypothesis vs the human reference, per language
  * how review / rejected segments fared (are the thresholds well placed?)

    python tools/audit_score.py --labels ~/Downloads/labels_audit.json
    python tools/audit_score.py --labels labels.json --out-dir /some/dir   # e.g. to score a test file elsewhere

Human reference text = the corrected transcript if the listener edited it, else the shown transcript when
the verdict was `correct`. Verdicts `cant_judge` are dropped; `not_speech` / `wrong_language` count as
not usable and have no reference text. The "all verified" leaderboard is biased toward the chosen model
(its text is the reference for clips marked correct); the "corrections only" one is not.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrcurate.common import load_config, read_jsonl  # noqa: E402
from asrcurate.textnorm import cer, normalize  # noqa: E402

USABLE = ("correct", "minor")
VERDICTS = ["correct", "minor", "wrong", "wrong_language", "not_speech"]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "p": (k / n if n else None), "lo": lo, "hi": hi}


def fmt_rate(r):
    if not r["n"]:
        return "n/a"
    return f"{r['p']*100:.1f}% ({r['k']}/{r['n']}) [{r['lo']*100:.0f}-{r['hi']*100:.0f}%]"


def mean_cer(vals):
    return {"n": len(vals), "mean": float(np.mean(vals)) if vals else None,
            "median": float(np.median(vals)) if vals else None}


def fc(d):
    return "n/a" if not d["n"] else f"{d['mean']:.3f} (med {d['median']:.3f}, n={d['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sample", default=None, help="frozen sample json (default: <output_dir>/review/audit_sample.json)")
    ap.add_argument("--out-dir", default=None, help="default: <output_dir>/review")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--target-precision", type=float, default=0.95)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out_dir) if a.out_dir else cfg.p("output_dir") / "review"
    sample_p = Path(a.sample) if a.sample else cfg.p("output_dir") / "review" / "audit_sample.json"
    sample = json.loads(sample_p.read_text()) if sample_p.exists() else {}
    man_p = Path(a.manifest) if a.manifest else cfg.p("work_dir") / "decide" / "manifest.jsonl"
    man = {r["segment_id"]: r for r in read_jsonl(man_p)} if man_p.exists() else {}
    labels = json.loads(Path(a.labels).expanduser().read_text())["labels"]

    recs = []  # one per labelled clip
    for sid, v in labels.items():
        verdict = v.get("verdict")
        if not verdict or verdict == "cant_judge":
            continue
        s = sample.get(sid)
        if s is None and sid in man:
            m = man[sid]
            s = {"status": m["status"], "lang": m.get("lang"), "duration": m["duration"], "text": m.get("text") or "",
                 "text_source": m.get("text_source"),
                 "hyps": {k: h.get("text", "") for k, h in (m.get("hyps") or {}).items()}}
        if s is None:
            print(f"warning: {sid} not in sample or manifest; skipped", file=sys.stderr)
            continue
        corr = (v.get("corrected") or "").strip()
        ref = corr if corr and normalize(corr) else (s["text"] if verdict == "correct" else None)
        recs.append({"id": sid, "verdict": verdict, "status": s["status"], "lang": s.get("lang"), "dur": s["duration"],
                     "text": s["text"], "hyps": s.get("hyps") or {}, "ref": ref, "explicit": bool(corr and normalize(corr)),
                     "source": s.get("text_source")})
    n_cj = sum(1 for v in labels.values() if v.get("verdict") == "cant_judge")
    if not recs:
        sys.exit("no usable labels (need verdicts other than can't-judge)")

    usable = lambda r: r["verdict"] in USABLE  # noqa: E731
    res: dict = {"n_labelled": len(recs), "n_cant_judge": n_cj, "target_precision": a.target_precision}

    # --- precision of each status
    langs = sorted({r["lang"] for r in recs})
    status_tbl = {}
    for st in ("accepted", "review", "rejected"):
        rs = [r for r in recs if r["status"] == st]
        status_tbl[st] = {
            "usable": rate(sum(map(usable, rs)), len(rs)),
            "strict": rate(sum(r["verdict"] == "correct" for r in rs), len(rs)),
            "verdicts": dict(Counter(r["verdict"] for r in rs)),
            "per_lang": {l: rate(sum(map(usable, [r for r in rs if r["lang"] == l])), sum(r["lang"] == l for r in rs))
                         for l in langs if any(r["lang"] == l for r in rs)},
        }
    res["status"] = status_tbl
    acc = [r for r in recs if r["status"] == "accepted"]
    # reweighted overall: each language's accepted precision weighted by its share of ALL accepted segments
    popn = Counter(r["lang"] for r in man.values() if r["status"] == "accepted" and r.get("text") is not None) if man else Counter()
    w_est = None
    if acc and popn:
        per = {l: np.mean([usable(r) for r in acc if r["lang"] == l]) for l in {r["lang"] for r in acc}}
        wsum = sum(popn[l] for l in per)
        if wsum:
            w_est = float(sum(popn[l] * per[l] for l in per) / wsum)
    res["accepted_reweighted_precision"] = w_est
    if acc:
        lo = status_tbl["accepted"]["usable"]["lo"]
        res["meets_target"] = {"point": status_tbl["accepted"]["usable"]["p"] >= a.target_precision,
                               "lower_bound": lo >= a.target_precision}

    # --- CER of chosen transcript vs human reference
    def chosen_cer(rs, explicit_only):
        return mean_cer([cer(r["ref"], r["text"]) for r in rs if r["ref"] is not None and (r["explicit"] or not explicit_only)])
    res["chosen_cer"] = {
        "accepted_corrections_only": chosen_cer(acc, True),
        "accepted_all_verified": chosen_cer(acc, False),
        "per_lang_corrections_only": {l: chosen_cer([r for r in acc if r["lang"] == l], True) for l in langs
                                      if any(r["lang"] == l for r in acc)},
    }

    # --- ground-truth leaderboard: every model's hypothesis vs the human reference
    def board(explicit_only):
        tbl: dict = {}
        for scope in ["ALL"] + langs:
            rs = [r for r in recs if r["ref"] is not None and (r["explicit"] or not explicit_only)
                  and (scope == "ALL" or r["lang"] == scope)]
            models = sorted({m for r in rs for m in r["hyps"]})
            row = {}
            for m in models:
                v = [cer(r["ref"], r["hyps"][m]) for r in rs if r["hyps"].get(m) is not None]
                if v:
                    row[m] = mean_cer(v)
            row["(chosen)"] = mean_cer([cer(r["ref"], r["text"]) for r in rs])
            if len(rs):
                tbl[scope] = row
        return tbl
    res["leaderboard_corrections_only"] = board(True)
    res["leaderboard_all_verified"] = board(False)

    # --- verdict breakdown by language for accepted
    res["accepted_verdicts_by_lang"] = {l: dict(Counter(r["verdict"] for r in acc if r["lang"] == l)) for l in langs
                                        if any(r["lang"] == l for r in acc)}

    # --- threshold read-out
    notes = []
    ac = status_tbl["accepted"]["usable"]
    if ac["n"]:
        if ac["lo"] >= a.target_precision:
            notes.append(f"accepted precision is above the {a.target_precision:.0%} target even at the lower bound; the accept threshold could be loosened.")
        elif ac["p"] >= a.target_precision:
            notes.append(f"accepted precision meets {a.target_precision:.0%} at the point estimate but the 95% interval dips below it; label more clips to be sure.")
        else:
            notes.append(f"accepted precision is BELOW the {a.target_precision:.0%} target; tighten the accept threshold (see calibrate.py).")
    for st in ("review", "rejected"):
        t = status_tbl[st]["usable"]
        if t["n"]:
            notes.append(f"{st}: {t['p']*100:.0f}% were usable ({t['k']}/{t['n']}). "
                         + ("Many good clips are being lost; this band's threshold looks too strict." if t["p"] >= 0.5 and st == "rejected"
                            else "Threshold looks reasonable." if st == "rejected" and t["p"] < 0.2
                            else "A mixed band, as expected for review." if st == "review" else ""))
    res["notes"] = notes
    res["sample_sizes"] = {st: len([r for r in recs if r["status"] == st]) for st in ("accepted", "review", "rejected")}

    # --- write
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    md = render_md(res, langs)
    (out / "audit_results.md").write_text(md)
    print(md)
    print(f"-> {out / 'audit_results.json'}\n-> {out / 'audit_results.md'}")


def render_md(res, langs):
    L = ["# Human audit results", "",
         f"Labelled clips scored: {res['n_labelled']} (excluded as can't-judge: {res['n_cant_judge']}); "
         f"by status: {res['sample_sizes']}.", ""]
    L += ["## Precision by pipeline status (usable = correct + minor), Wilson 95% interval", "",
          "| status | usable | strict (correct only) | verdicts |", "|---|---|---|---|"]
    for st, t in res["status"].items():
        L.append(f"| {st} | {fmt_rate(t['usable'])} | {fmt_rate(t['strict'])} | {t['verdicts']} |")
    if res.get("accepted_reweighted_precision") is not None:
        L += ["", f"Accepted precision reweighted to the real language mix of accepted segments: "
                  f"**{res['accepted_reweighted_precision']*100:.1f}%** (the sample over-represents small languages)."]
    L += ["", "### Accepted precision per language", "", "| lang | usable |", "|---|---|"]
    for l, r in res["status"]["accepted"]["per_lang"].items():
        L.append(f"| {l} | {fmt_rate(r)} |")
    L += ["", "## Human-measured CER of the chosen transcript (accepted)", "",
          f"* against explicit corrections only: {fc(res['chosen_cer']['accepted_corrections_only'])}",
          f"* all verified clips (clips marked correct count as 0): {fc(res['chosen_cer']['accepted_all_verified'])}", "",
          "| lang | CER vs corrections |", "|---|---|"]
    for l, d in res["chosen_cer"]["per_lang_corrections_only"].items():
        L.append(f"| {l} | {fc(d)} |")
    for title, key in (("Model leaderboard, corrections only (unbiased; lower CER is better)", "leaderboard_corrections_only"),
                       ("Model leaderboard, all verified clips (biased toward the chosen model)", "leaderboard_all_verified")):
        L += ["", f"## {title}", ""]
        b = res[key]
        models = sorted({m for row in b.values() for m in row})
        L += ["| lang | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        for scope, row in b.items():
            L.append(f"| {scope} | " + " | ".join(f"{row[m]['mean']:.3f} (n={row[m]['n']})" if m in row else "-" for m in models) + " |")
    L += ["", "## Are the thresholds well placed?", ""] + [f"* {n}" for n in res["notes"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
