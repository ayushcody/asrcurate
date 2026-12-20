"""Cascade analysis: specialist-only gate, checkers only where the specialist looks uncertain.
Read-only on the pipeline; run from the project root: .venv/bin/python experiments/cascade_analysis.py
Reference label = full-panel decision (status), no human ground truth."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from asrcurate.textnorm import normalize, repetition_stats, script_profile  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
V, SCRIPTS = CFG["validate"], CFG["text"]["scripts"]
# decode cost, minutes per audio hour (README): whisper 42/4.9 T4, mms 18/4.9 T4, indic 10/4.91 CPU, qwen 7.5/0.97 T4
RATE = {"whisper": 42 / 4.9, "mms": 18 / 4.9, "indicconformer": 10 / 4.91, "qwen": 7.5 / 0.97}
DEVICE = {"whisper": "t4", "mms": "t4", "qwen": "t4", "indicconformer": "cpu"}
THRESH = [None, -0.5, -0.6, -0.7, -0.8, -0.9, -1.0, -1.1, -1.25, -1.5, -2.0, -2.5, -3.0, -4.0]  # None = no ctc gate


def specialist(r):
    return "whisper" if r["lang"] == "en" else "indicconformer"


def load():
    rows = [json.loads(l) for l in (ROOT / "data/work/decide/manifest.jsonl").read_text().splitlines()]
    # hard-failed segments (too_short / quality) are rejected before ASR matters: outside the cascade universe
    live = [r for r in rows if not r["hard_fail"]]
    for r in live:
        sp = specialist(r)
        h = (r.get("hyps") or {}).get(sp) or {}
        r["_sp"] = sp
        r["_ctc"] = h.get("ctc_score")
        r["_oov"] = h.get("ctc_oov")
        r["_text"] = h.get("text", "")
        r["_h"] = r["duration"] / 3600
        r["_panel"] = list((r.get("hyps") or {}).keys())
        r["_sane"], r["_why_insane"] = sane(r)
        fl = r.get("flags") or []
        r["_lid_clean"] = (r.get("lang_conf", 0) >= 0.95 and r.get("lang_models_agree", True)
                           and not any(f.startswith("lid_") and f != "lid_resolved_by_ctc" and not f.startswith("lid_relabelled") for f in fl))
    return rows, live


def sane(r):
    """Checks that need only the specialist's own text (no checker model)."""
    t = r["_text"]
    if not normalize(t):
        return False, "empty"
    exp = SCRIPTS.get(r["lang"], "Latin")
    rep, sp = repetition_stats(t), script_profile(t, exp)
    rc = V["repetition"]
    if rep["n_words"] >= 5 and rep["unique_ratio"] <= rc["min_unique_word_ratio"]:
        return False, "repeated_words"
    if rep["max_trigram_repeats"] > rc["max_ngram_repeats"] or rep["longest_word"] > rc["max_word_chars"] \
            or rep["max_char_run"] >= 6 or rep["max_unit_repeats"] >= 6:
        return False, "repetition"
    if sp["letters"] and sp["wrong_share"] > 1 - V["min_script_purity"]:
        return False, "wrong_script"
    if sp["latin_share"] > 0.3:
        return False, "code_mixed_latin"
    if any(c.isdigit() for c in t):
        return False, "digits"
    speech = max(0.3, r["duration"] * r.get("speech_ratio", 1.0))
    cps = len(normalize(t).replace(" ", "")) / speech
    cc = V["chars_per_sec"]
    if cps > cc["max"] or (cps < cc["min"] and speech >= cc["min_speech_sec"]):
        return False, "speaking_rate"
    return True, None


def gate(r, t, kind):
    if r["_ctc"] is None or (r["_oov"] or 0) > 0.3:
        return False
    if t is not None and r["_ctc"] < t:
        return False
    if kind == "ctc+lid+text":
        return r["_lid_clean"] and r["_sane"]
    return True


def cost(rs, skip_mask):
    """Minutes of decode: baseline = full panel; cascade = specialist + mms always, other checkers only if not skipped."""
    base = {"t4": 0.0, "cpu": 0.0}
    casc = {"t4": 0.0, "cpu": 0.0}
    for r, sk in zip(rs, skip_mask):
        for m in r["_panel"]:
            c = RATE[m] * r["_h"]
            base[DEVICE[m]] += c
            if m in (r["_sp"], "mms") or not sk:
                casc[DEVICE[m]] += c
    return base, casc


def evaluate(rs, mask):
    hrs = np.array([r["_h"] for r in rs])
    m = np.array(mask)
    out = {"n": len(rs), "hours": float(hrs.sum()), "n_skip": int(m.sum()), "hours_skip": float(hrs[m].sum())}
    out["pct_seg_skip"] = 100 * out["n_skip"] / max(1, len(rs))
    out["pct_hours_skip"] = 100 * out["hours_skip"] / max(1e-9, out["hours"])
    base, casc = cost(rs, mask)
    tb, tc = sum(base.values()), sum(casc.values())
    out.update(base_min=tb, cascade_min=tc, pct_time_saved=100 * (1 - tc / tb) if tb else 0.0,
               t4_pct_saved=100 * (1 - casc["t4"] / base["t4"]) if base["t4"] else 0.0)
    sk = [r for r, k in zip(rs, mask) if k]
    st = {s: sum(r["_h"] for r in sk if r["status"] == s) for s in ("accepted", "review", "rejected")}
    h = max(out["hours_skip"], 1e-12)
    out["skipped_status_pct_hours"] = {s: 100 * v / h for s, v in st.items()}
    out["skipped_status_n"] = dict(Counter(r["status"] for r in sk))
    out["false_accept_hours"] = st["review"] + st["rejected"]
    out["false_accept_pct_of_skipped_hours"] = 100 * out["false_accept_hours"] / h
    why = defaultdict(float)
    for r in sk:
        if r["status"] != "accepted":
            for x in r["decision_reasons"] or ["?"]:
                why[x] += r["_h"]
    out["false_accept_reasons_hours"] = dict(sorted(why.items(), key=lambda kv: -kv[1]))
    # accepted hours the gate does NOT skip (still decoded by checkers, no loss: just no saving)
    out["accepted_hours_not_skipped"] = float(sum(r["_h"] for r, k in zip(rs, mask) if not k and r["status"] == "accepted"))
    out["skipped_text_is_specialist_pct_hours"] = 100 * sum(r["_h"] for r in sk if r["text_source"] == r["_sp"]) / h
    return out


def boot_ci(rs, mask, n=1000, seed=0):
    """Source-level (cluster) bootstrap CI of non-accepted share of skipped hours."""
    by = defaultdict(lambda: [0.0, 0.0])
    for r, k in zip(rs, mask):
        if k:
            by[r["source_id"]][0] += r["_h"]
            by[r["source_id"]][1] += r["_h"] if r["status"] != "accepted" else 0
    a = np.array(list(by.values()))
    if len(a) < 2:
        return None
    rng, v = np.random.default_rng(seed), []
    for _ in range(n):
        s = a[rng.integers(0, len(a), len(a))].sum(0)
        v.append(100 * s[1] / s[0] if s[0] else np.nan)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)), len(a)]


def main():
    rows, live = load()
    res = {"universe": {"rows_total": len(rows), "rows_live": len(live), "hours_live": sum(r["_h"] for r in live),
                        "hard_fail_excluded": len(rows) - len(live),
                        "reference_status_pct_hours": {s: 100 * sum(r["_h"] for r in live if r["status"] == s) / sum(r["_h"] for r in live)
                                                       for s in ("accepted", "review", "rejected")},
                        "specialist_ctc_missing": sum(r["_ctc"] is None for r in live),
                        "rates_min_per_audio_hour": RATE},
           "sweep": {}}
    for kind in ("ctc", "ctc+lid+text"):
        res["sweep"][kind] = []
        for t in THRESH:
            mask = [gate(r, t, kind) for r in live]
            e = evaluate(live, mask)
            e["threshold"] = t
            res["sweep"][kind].append(e)
    # recommendation: loosest threshold per gate with <=2% (and <=1%) non-accepted skipped hours
    res["recommend"] = {}
    for kind in res["sweep"]:
        for cap in (1.0, 2.0):
            ok = [e for e in res["sweep"][kind] if e["n_skip"] > 0 and e["false_accept_pct_of_skipped_hours"] <= cap]
            best = max(ok, key=lambda e: e["pct_time_saved"]) if ok else None
            res["recommend"][f"{kind}@<={cap}%"] = best
    # per language at the recommended (<=2%) combined gate, and at its threshold for the ctc-only gate
    rec = res["recommend"].get("ctc+lid+text@<=2.0%")
    if rec:
        t, per = rec["threshold"], {}
        res["per_language_gate"] = {"kind": "ctc+lid+text", "threshold": t}
        for lang in sorted({r["lang"] for r in live}):
            rs = [r for r in live if r["lang"] == lang]
            e = evaluate(rs, [gate(r, t, "ctc+lid+text") for r in rs])
            e["small_n"] = len(rs) < 50
            e["base_nonaccepted_pct_hours"] = 100 * sum(r["_h"] for r in rs if r["status"] != "accepted") / sum(r["_h"] for r in rs)
            per[lang] = e
        res["per_language"] = per
        mask = [gate(r, t, "ctc+lid+text") for r in live]
        res["recommend_bootstrap_ci_nonaccepted_pct"] = boot_ci(live, mask)
        res["nonaccepted_skipped_segments"] = [
            {"id": r["segment_id"], "lang": r["lang"], "dur": r["duration"], "status": r["status"], "ctc": r["_ctc"],
             "reasons": r["decision_reasons"], "text_source": r["text_source"]}
            for r, k in zip(live, mask) if k and r["status"] != "accepted"][:60]
    (ROOT / "experiments/cascade_analysis.json").write_text(json.dumps(res, indent=1, default=float))
    plot(res)
    md(res)


def plot(res):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for kind, c in (("ctc", "tab:blue"), ("ctc+lid+text", "tab:red")):
        es = [e for e in res["sweep"][kind] if e["n_skip"]]
        ax.plot([e["false_accept_pct_of_skipped_hours"] for e in es], [e["pct_time_saved"] for e in es], "o-", c=c, label=kind)
    ax.axvline(2, ls="--", c="grey", lw=0.8)
    ax.set_xlabel("non-accepted share of skipped hours (%)")
    ax.set_ylabel("decode time saved (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "experiments/cascade_analysis.png", dpi=130)


def md(res):
    u = res["universe"]
    L = [f"# Cascade analysis (specialist-only gate)", "",
         f"Universe: {u['rows_live']} non-hard-fail segments, {u['hours_live']:.2f} h (hard-fails excluded). Reference (full panel): "
         + ", ".join(f"{k} {v:.1f}%" for k, v in u["reference_status_pct_hours"].items()) + " of hours. No human labels.", "",
         "Gate = specialist ctc_score >= t, ctc_oov <= 0.3, plus (combined) clean LID and specialist-text sanity checks. Saving = decode minutes, MMS+specialist always run.", "",
         "| gate | t | skip % seg | skip % hrs | time saved % | accepted / review / rejected % of skipped hrs | non-acc hrs |", "|---|---|---|---|---|---|---|"]
    show = {"ctc": (-1.0, -1.5, -2.0), "ctc+lid+text": (None, -0.8, -1.0, -1.25, -1.5, -2.0, -3.0)}
    for kind in res["sweep"]:
        for e in res["sweep"][kind]:
            if not e["n_skip"] or e["threshold"] not in show[kind]:
                continue
            s = e["skipped_status_pct_hours"]
            L.append(f"| {kind} | {e['threshold']} | {e['pct_seg_skip']:.0f} | {e['pct_hours_skip']:.0f} | {e['pct_time_saved']:.0f} | "
                     f"{s['accepted']:.1f} / {s['review']:.1f} / {s['rejected']:.1f} | {e['false_accept_hours']:.3f} |")
    L.append("")
    for k in ("ctc@<=2.0%", "ctc+lid+text@<=1.0%", "ctc+lid+text@<=2.0%"):
        e = res["recommend"].get(k)
        if e:
            L.append(f"Rec {k}: t={e['threshold']}: skip {e['pct_seg_skip']:.0f}% segs/{e['pct_hours_skip']:.0f}% hrs, saves {e['pct_time_saved']:.0f}% decode "
                     f"(T4 {e['t4_pct_saved']:.0f}%), non-acc {e['false_accept_hours']:.3f} h = {e['false_accept_pct_of_skipped_hours']:.2f}%; reasons: "
                     + ", ".join(f"{a} {b:.3f}h" for a, b in list(e['false_accept_reasons_hours'].items())[:3]))
    ci = res.get("recommend_bootstrap_ci_nonaccepted_pct")
    if ci:
        L.append(f"Source-clustered bootstrap 95% CI of non-accepted % at the combined <=2% point: {ci[0]:.1f}-{ci[1]:.1f}% ({ci[2]} sources).")
    pl = res.get("per_language", {})
    if pl:
        L.append("Per language at that gate (skip % hrs / non-acc % of skipped; * = n<50): " + "; ".join(
            f"{k}{'*' if e['small_n'] else ''} {e['pct_hours_skip']:.0f}/{e['false_accept_pct_of_skipped_hours']:.1f}" for k, e in pl.items() if e["n_skip"]))
    L += ["", "Caveat: the reference is the full panel's own decision, not human truth; details in the JSON."]
    (ROOT / "experiments/cascade_analysis.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
