"""Make a self-contained HTML page for listening to segments and labelling transcripts.

Two modes:
  queue : the review band (status == review), most informative first (shows status, reasons, all model hyps)
  audit : the human ground-truth audit. A random sample stratified over (status x language), sized to a
          listening budget. Pipeline verdict and source model are HIDDEN from the listener; the sample
          (with the true status, model hyps) is frozen in data/output/review/audit_sample.json for scoring.

Quick audit (about 30 minutes, mostly `accepted` because its precision is the key number):

    python tools/review_page.py --mode audit --minutes 30                 # all languages
    python tools/review_page.py --mode audit --minutes 30 --langs hi,kn   # only languages you understand
    open data/output/review/audit.html
    # listen, label, "Download labels" -> ~/Downloads/labels_audit.json
    python tools/audit_score.py --labels ~/Downloads/labels_audit.json     # error rates + model leaderboard
    python tools/calibrate.py   --labels ~/Downloads/labels_audit.json     # (optional) refit thresholds

Sizing: audio budget = minutes*60 / --overhead (default 3x listening overhead). The budget is split by
--mix (default accepted 70% / review 15% / rejected 15%); inside a status it is split over languages
proportionally to sqrt(#segments), so small languages are not drowned. Clips longer than --max-dur
(default 20 s) are excluded so the page holds more, shorter clips (this is a documented sampling bias).
The old fixed-size sampler is still available with --per-cell N (ignores --minutes).

Page keys: 1 correct, 2 minor, 3 wrong, 4 wrong language, 5 not speech, 6 can't judge,
Space play/pause, R replay, J/Right next, K/Left previous, E edit transcript, Ctrl+Enter (in the box) next,
Esc leave the box. The edit box is prefilled with the shown transcript; only changed text is exported
as `corrected`. Progress lives in localStorage; "Download labels" exports JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrcurate.common import load_audio, load_config, read_jsonl, write_flac  # noqa: E402

VERDICTS = ["correct", "minor", "wrong", "wrong_language", "not_speech", "cant_judge"]


def sample_audit(rows, minutes, overhead, mix, max_dur, min_dur, rng):
    """Time-budgeted stratified sample. Returns list of rows (unshuffled)."""
    budget = minutes * 60.0 / overhead
    rows = [r for r in rows if min_dur <= r["duration"] <= max_dur]
    pick = []
    for status, share in mix.items():
        sb = budget * share
        cells = defaultdict(list)
        for r in rows:
            if r["status"] == status:
                cells[r.get("lang")].append(r)
        if not cells or sb <= 0:
            continue
        wsum = sum(math.sqrt(len(v)) for v in cells.values())
        chosen, used, left = [], 0.0, []
        for lang, rs in cells.items():
            rs = rs[:]
            rng.shuffle(rs)
            quota, acc = sb * math.sqrt(len(rs)) / wsum, 0.0
            for i, r in enumerate(rs):
                if acc + r["duration"] > quota and acc > 0:
                    left += rs[i:]
                    break
                chosen.append(r)
                acc += r["duration"]
            used += acc
        rng.shuffle(left)  # second pass: use whatever budget unused languages left over
        for r in left:
            if used + r["duration"] <= sb:
                chosen.append(r)
                used += r["duration"]
        pick += chosen
    return pick


def mp3_data_uri(wav, sr=16000, kbps=48):
    """Encode a clip as an MP3 data URI, so the page is one self-contained file that plays in
    every browser and viewer (FLAC files next to the page fail in Safari-based previews and in
    viewers that do not serve neighbouring files). Peak-normalised to -1 dBFS for listening."""
    import base64
    import subprocess

    import numpy as np

    x = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1e-4:
        x = x * (0.89 / peak)
    mp3 = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1",
                          "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-f", "mp3", "pipe:1"],
                         input=x.tobytes(), capture_output=True, check=True).stdout
    return "data:audio/mpeg;base64," + base64.b64encode(mp3).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["queue", "audit"], default="audit")
    ap.add_argument("--minutes", type=float, default=30, help="audit: wall-clock minutes you will spend")
    ap.add_argument("--overhead", type=float, default=3.0, help="audit: listening overhead factor (3 = 3x audio length)")
    ap.add_argument("--mix", default="accepted=0.70,review=0.15,rejected=0.15", help="audit: share of the budget per status")
    ap.add_argument("--langs", default="", help="audit: comma-separated language codes to restrict to, e.g. hi,kn")
    ap.add_argument("--max-dur", type=float, default=20.0, help="audit: skip clips longer than this (s)")
    ap.add_argument("--min-dur", type=float, default=1.0, help="audit: skip clips shorter than this (s)")
    ap.add_argument("--per-cell", type=int, default=0, help="audit: legacy fixed samples per (status, language); overrides --minutes")
    ap.add_argument("--limit", type=int, default=0, help="max clips (0 = no cap)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-embed", dest="embed", action="store_false",
                    help="write FLAC clips next to the page instead of embedding MP3 in it")
    a = ap.parse_args()
    cfg = load_config(a.config)
    final = cfg.p("work_dir") / "fillers" / "manifest.jsonl"
    rows = read_jsonl(final if final.exists() else cfg.p("work_dir") / "decide" / "manifest.jsonl")
    rows = [r for r in rows if r.get("text") is not None and r["status"] in ("accepted", "review", "rejected")]
    rng = random.Random(cfg["run"]["seed"] if a.seed is None else a.seed)
    langs = [x.strip() for x in a.langs.split(",") if x.strip()]
    if langs:
        rows = [r for r in rows if r.get("lang") in langs]
    if a.mode == "queue":
        pick = sorted([r for r in rows if r["status"] == "review"], key=lambda r: -r.get("review_priority", 0))
        pick = pick[: a.limit] if a.limit else pick
    elif a.per_cell:
        cells = defaultdict(list)
        for r in rows:
            cells[(r["status"], r.get("lang"))].append(r)
        pick = []
        for key in sorted(cells, key=str):
            pick += rng.sample(cells[key], min(a.per_cell, len(cells[key])))
        rng.shuffle(pick)
        pick = pick[: a.limit] if a.limit else pick
    else:
        mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
        if not langs:  # default: skip languages too rare to say anything about
            cnt = defaultdict(int)
            for r in rows:
                cnt[r.get("lang")] += 1
            rows = [r for r in rows if cnt[r.get("lang")] >= 15]
        pick = sample_audit(rows, a.minutes, a.overhead, mix, a.max_dur, a.min_dur, rng)
        rng.shuffle(pick)  # labeller must not see the pipeline's verdict order

    out = cfg.p("output_dir") / "review"
    clips = out / f"{a.mode}_clips"
    if not a.embed:
        clips.mkdir(parents=True, exist_ok=True)
    items, sample = [], {}
    for r in pick:
        wav = load_audio(cfg.p("work_dir") / r["audio_path"], start=r["start"], end=r["end"])
        if a.embed:
            src = mp3_data_uri(wav)
        else:
            f = clips / f"{r['segment_id']}.flac"
            if not f.exists():
                write_flac(f, wav)
            src = f"{a.mode}_clips/{f.name}"
        hyps = {k: h.get("text", "") for k, h in (r.get("hyps") or {}).items()}
        q = a.mode == "queue"
        items.append({"id": r["segment_id"], "audio": src, "lang": r.get("lang"),
                      "dur": r["duration"], "text": r.get("text") or "",
                      # audit: no hyps, status or source model in the page (avoid anchoring the labeller)
                      "hyps": hyps if q else None,
                      "status": r["status"] if q else None,
                      "reasons": r.get("decision_reasons") if q else None})
        sample[r["segment_id"]] = {"status": r["status"], "lang": r.get("lang"), "duration": r["duration"],
                                   "text": r.get("text") or "", "text_source": r.get("text_source"), "hyps": hyps}
    page = out / f"{a.mode}.html"
    blob = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    page.write_text(TEMPLATE.replace("__MODE__", a.mode).replace("__VERDICTS__", json.dumps(VERDICTS))
                    .replace("__ITEMS__", blob), encoding="utf-8")
    print(f"{len(items)} items -> {page}")
    if a.mode == "audit":
        (out / "audit_sample.json").write_text(json.dumps(sample, ensure_ascii=False, indent=1), encoding="utf-8")
        tot = defaultdict(float)
        n = defaultdict(int)
        for r in pick:
            tot[r["status"]] += r["duration"]
            n[r["status"]] += 1
        print(f"audio {sum(tot.values())/60:.1f} min (~{sum(tot.values())*a.overhead/60:.0f} min at {a.overhead:g}x); "
              + ", ".join(f"{s}: {n[s]} clips / {tot[s]/60:.1f} min" for s in ("accepted", "review", "rejected")))
        bl = defaultdict(int)
        for r in pick:
            bl[(r["status"], r.get("lang"))] += 1
        print("by status x lang:", {f"{s}/{l}": c for (s, l), c in sorted(bl.items(), key=str)})
        print(f"frozen sample (true statuses, for scoring; do not open before labelling) -> {out / 'audit_sample.json'}")


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><title>ASR review - __MODE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--paper:#F4F7F4;--surface:#fff;--ink:#16201B;--muted:#4A564F;--line:#D6DED8;--accent:#1F7A4A;--accent-ink:#fff;--soft:#EAF1EC;--shadow:0 1px 2px rgba(22,32,27,.06),0 6px 20px rgba(22,32,27,.07)}
@media (prefers-color-scheme:dark){:root{--paper:#111814;--surface:#18211C;--ink:#E8EFEA;--muted:#A3B0A8;--line:#2B3830;--accent:#4CC488;--accent-ink:#0B1410;--soft:#1F2B24;--shadow:0 1px 2px rgba(0,0,0,.4),0 6px 20px rgba(0,0,0,.3)}}
*{box-sizing:border-box}
body{font:15px/1.55 "Manrope",ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;max-width:1100px;margin:0 auto;padding:0 16px 48px;color:var(--ink);background:var(--paper);-webkit-text-size-adjust:100%}
a{color:var(--accent)}
.back{display:inline-block;margin:12px 0 4px;font-size:13px;font-weight:600;color:var(--accent);text-decoration:none}
.back:hover{text-decoration:underline}
header{position:sticky;top:0;background:var(--paper);padding:8px 0 10px;border-bottom:1px solid var(--line);z-index:2}
.top{display:flex;gap:10px 12px;align-items:center;flex-wrap:wrap}
#prog{color:var(--muted);font-size:13px}
.meta{color:var(--muted);font-size:13px;overflow-wrap:anywhere}.hyp{font-size:13px;color:var(--muted);margin:2px 0;overflow-wrap:anywhere}
.card{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:18px;margin:16px 0;box-shadow:var(--shadow)}
#shown{font-size:20px;line-height:1.6;margin:8px 0;padding:10px 12px;background:var(--soft);border-radius:10px;overflow-wrap:anywhere}
textarea{width:100%;font:18px/1.5 "Manrope",ui-sans-serif,system-ui,sans-serif;min-height:80px;padding:10px 12px;color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:10px}
textarea:focus{outline:2px solid var(--accent);outline-offset:1px}
button{padding:7px 16px;border:1px solid var(--accent);border-radius:999px;background:var(--accent);color:var(--accent-ink);cursor:pointer;font:600 14px "Manrope",ui-sans-serif,system-ui,sans-serif}
button:hover{filter:brightness(1.08)}
button.v{margin:0 6px 8px 0;background:transparent;color:var(--accent)}
button.v.on{background:var(--accent);color:var(--accent-ink)}
#clr,#rst,#prev{background:transparent;color:var(--accent)}
kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;font-size:12px;background:var(--surface)}
#dots{display:flex;flex-wrap:wrap;gap:3px;margin-top:8px;max-height:96px;overflow:auto}
#dots span{width:14px;height:14px;border-radius:3px;background:var(--line);cursor:pointer;display:inline-block}
#dots span.d{background:var(--accent)}#dots span.s{background:#e0b040}#dots span.cur{outline:2px solid var(--ink)}
audio{width:100%;display:block;margin:8px 0}
.help{margin-top:6px}
@media (max-width:600px){body{padding:0 12px 40px}.card{padding:14px}#shown{font-size:18px}button{padding:9px 16px}.help kbd{display:none}.keys{display:none}}
</style></head><body>
<a class="back" href="/">Back to the submission</a>
<header><div class="top"><b>ASR transcript review (__MODE__)</b><span id="prog"></span>
<button id="dlb">Download labels</button><button id="clr" title="forget all saved labels in this browser">Reset</button></div>
<div class="meta help">Listen, then judge whether the shown transcript matches the speech. <b>minor</b> = 1-2 small word errors;
<b>wrong</b> = wrong/missing/extra words. If you can, fix the text in the box (prefilled; only changes are saved).
<span class="keys">Keys: <kbd>1</kbd> correct <kbd>2</kbd> minor <kbd>3</kbd> wrong <kbd>4</kbd> wrong language <kbd>5</kbd> not speech <kbd>6</kbd> can't judge
&middot; <kbd>Space</kbd> play/pause <kbd>R</kbd> replay <kbd>J</kbd>/<kbd>K</kbd> next/prev <kbd>E</kbd> edit text
&middot; in box: <kbd>Ctrl+Enter</kbd> next, <kbd>Esc</kbd> leave.</span></div>
<div id="dots"></div></header>
<div class="card" id="card"></div>
<script>
const ITEMS = __ITEMS__; const MODE = "__MODE__"; const VERDICTS = __VERDICTS__;
const VNAMES = {correct:"correct", minor:"minor errors", wrong:"wrong", wrong_language:"wrong language", not_speech:"not speech", cant_judge:"can't judge"};
const KEY = "asr_review_" + MODE;
const store = (() => { try { const t="__t"; localStorage.setItem(t,t); localStorage.removeItem(t); return localStorage; } catch(e) { return null; } })();
const S = JSON.parse((store && store.getItem(KEY)) || "{}");
let idx = 0;
const $ = id => document.getElementById(id);
const esc = s => (s||"").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function save(){ if (store) store.setItem(KEY, JSON.stringify(S)); prog(); }
function prog(){
  const done = ITEMS.filter(it => (S[it.id]||{}).verdict);
  const rest = ITEMS.filter(it => !(S[it.id]||{}).verdict).reduce((a,it) => a + it.dur, 0);
  $("prog").textContent = done.length + " / " + ITEMS.length + " labelled, ~" + Math.ceil(rest*3/60) + " min left" + (store ? "" : " (not saved on reload - download labels)");
  document.querySelectorAll("#dots span").forEach((d,i) => { const v=(S[ITEMS[i].id]||{}).verdict;
    d.className = (v ? (v==="cant_judge"?"s":"d") : "") + (i===idx?" cur":""); });
}
function show(i){
  idx = Math.max(0, Math.min(ITEMS.length-1, i)); const it = ITEMS[idx], st = S[it.id] || {};
  const hy = it.hyps ? Object.entries(it.hyps).map(([k,v]) => `<div class="hyp"><b>${esc(k)}:</b> ${esc(v)}</div>`).join("") : "";
  $("card").innerHTML = `<div class="meta">#${idx+1} of ${ITEMS.length} &middot; language: <b>${esc(it.lang)}</b> &middot; ${it.dur.toFixed(1)}s
    ${it.status ? "&middot; pipeline: "+it.status+" ("+(it.reasons||[]).join(", ")+")" : ""}</div>
    <audio id="au" controls preload="auto" src="${it.audio}"></audio>
    <div class="meta">Transcript shown:</div><div id="shown">${esc(it.text)}</div>${hy}
    <div style="margin:10px 0">${VERDICTS.map((v,n) => `<button class="v ${st.verdict===v?"on":""}" data-v="${v}">${n+1} ${VNAMES[v]}</button>`).join("")}</div>
    <div class="meta">Corrected transcript (optional - edit the text below):</div>
    <textarea id="ta"></textarea>
    <div style="margin-top:10px"><button id="prev">&larr; prev</button> <button id="next">next &rarr;</button>
    <button id="rst" title="restore the shown text">reset text</button></div>`;
  const ta = $("ta"); ta.value = st.corrected != null ? st.corrected : it.text;
  ta.oninput = () => { const o = S[it.id] = S[it.id] || {};
    if (ta.value === it.text) delete o.corrected; else o.corrected = ta.value; save(); };
  $("rst").onclick = () => { ta.value = it.text; ta.oninput(); };
  document.querySelectorAll("button.v").forEach(b => b.onclick = () => setV(b.dataset.v));
  $("prev").onclick = () => show(idx-1); $("next").onclick = () => show(idx+1);
  $("au").play().catch(() => {}); prog();
}
function setV(v){
  const it = ITEMS[idx]; S[it.id] = {...(S[it.id]||{}), verdict: v, t: Date.now()}; save();
  document.querySelectorAll("button.v").forEach(b => b.classList.toggle("on", b.dataset.v === v));
  if (v === "minor" || v === "wrong") $("ta").focus(); else if (idx < ITEMS.length-1) show(idx+1);
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); e.target.blur(); show(idx+1); }
    else if (e.key === "Escape") e.target.blur();
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase(), au = $("au");
  if (k >= "1" && k <= "6") setV(VERDICTS[+k-1]);
  else if (k === " ") { e.preventDefault(); au.paused ? au.play() : au.pause(); }
  else if (k === "r") { au.currentTime = 0; au.play(); }
  else if (k === "j" || k === "arrowright") show(idx+1);
  else if (k === "k" || k === "arrowleft") show(idx-1);
  else if (k === "e") { e.preventDefault(); $("ta").focus(); }
});
$("dlb").onclick = () => {
  const blob = new Blob([JSON.stringify({mode: MODE, exported_at: new Date().toISOString(), labels: S}, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "labels_" + MODE + ".json"; a.click(); };
$("clr").onclick = () => { if (confirm("Delete all saved labels in this browser?")) { for (const k in S) delete S[k]; save(); show(idx); } };
const dots = $("dots");
ITEMS.forEach((it,i) => { const s = document.createElement("span"); s.title = "#"+(i+1); s.onclick = () => show(i); dots.appendChild(s); });
show(ITEMS.findIndex(it => !(S[it.id]||{}).verdict) >= 0 ? ITEMS.findIndex(it => !(S[it.id]||{}).verdict) : 0);
</script></body></html>"""

if __name__ == "__main__":
    main()
