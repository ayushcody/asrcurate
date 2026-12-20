"""The pipeline, drawn: which stage does what, which model hears each language, where the audio goes.

Built by `python -m asrcurate.report` next to report.md:
  * report/pipeline.html: one self-contained interactive page with a language selector
    (stage flow with branch-offs sized by hours, the model routing for that language with its
    measured FLEURS error rates, the outcome and its reasons, and a languages x models matrix);
  * report/pipeline_routing.png: the same matrix as a static picture for report.md and the README;
  * index.html at the top of the output folder, linking every page.
All numbers come from the run's own manifests and config; nothing is typed in by hand.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LANG_NAMES = {"as": "Assamese", "bn": "Bengali", "brx": "Bodo", "doi": "Dogri", "en": "English", "gu": "Gujarati",
              "hi": "Hindi", "kn": "Kannada", "kok": "Konkani", "ks": "Kashmiri", "mai": "Maithili", "ml": "Malayalam",
              "mni": "Manipuri", "mr": "Marathi", "ne": "Nepali", "or": "Odia", "pa": "Punjabi", "sa": "Sanskrit",
              "sat": "Santali", "sd": "Sindhi", "ta": "Tamil", "te": "Telugu", "ur": "Urdu"}
MODELS = {
    "indicconformer": {"name": "IndicConformer-600M", "by": "AI4Bharat", "licence": "MIT",
                       "what": "Conformer trained on Indian-language speech, 22 languages"},
    "indictranscribe": {"name": "Indic-Transcribe-core", "by": "Bodhan AI", "licence": "Indic Open Model Licence",
                        "what": "Indian-language ASR + language ID; its text may not train a hosted model, so it only checks"},
    "mms": {"name": "MMS-1B-all", "by": "Meta", "licence": "CC-BY-NC-4.0",
            "what": "wav2vec2 CTC with a small adapter per language, 1,100+ languages; also the forced-alignment checker"},
    "whisper": {"name": "Whisper large-v3", "by": "OpenAI", "licence": "Apache-2.0",
                "what": "encoder-decoder, 99 languages; strong on English, weak on Indian languages"},
    "qwen": {"name": "Qwen3-ASR-1.7B", "by": "Qwen", "licence": "Apache-2.0",
             "what": "LLM-based ASR; here only Hindi and English"},
}
MODEL_ORDER = ["indicconformer", "indictranscribe", "mms", "whisper", "qwen"]


def routing(cfg, lang):
    """Each model's role for `lang`: the preferred writer, other writers, checkers, or not able to hear it."""
    from .stages.asr import panel_for
    ac = cfg["asr"]
    panel = panel_for(cfg, lang)
    prim = (ac.get("primary") or {}).get(lang) or (ac.get("primary") or {}).get("default") or []
    co = set(ac.get("checker_only") or [])
    writers = [m for m in prim if m in panel and m not in co] + [m for m in panel if m not in prim and m not in co]
    fam = {m: i for i, g in enumerate(ac.get("families") or []) for m in g}
    roles = {}
    for m in MODEL_ORDER:
        if m not in panel:
            roles[m] = "none"
        elif writers and m == writers[0]:
            roles[m] = "writer"
        elif m in writers:
            roles[m] = "alt_writer"
        elif m in co and writers and fam.get(m) is not None and fam.get(m) == fam.get(writers[0]):
            roles[m] = "family_checker"
        else:
            roles[m] = "checker"
    esc = ac.get("escalation") or {}
    escalated = ([m for m in panel if m in (esc.get("models") or []) and lang not in (esc.get("skip_langs") or [])]
                 if esc.get("enabled") else [])
    return {"panel": panel, "writers": writers, "roles": roles, "escalated": escalated}


def _key(r):
    return r.get("lang") or r.get("quick_lang") or "unknown"


def stats(rows, split_of):
    """Per language (and 'all'): the stage flow, final outcome, reasons and who wrote the transcripts."""
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[_key(r)].append(r)
        groups["all"].append(r)
    for lang, rs in groups.items():
        h = lambda xs: round(sum(x["duration"] for x in xs) / 3600, 4)  # noqa: E731
        st0 = lambda r: r.get("status_before_filler") or r["status"]  # noqa: E731
        seg = [r for r in rs if r.get("fail_stage") == "segment"]
        qual = [r for r in rs if r.get("fail_stage") == "quality"]
        live = [r for r in rs if not r.get("fail_stage")]
        relab = [r for r in live if r.get("lang_acoustic") and r.get("lang") and r["lang_acoustic"] != r["lang"]]
        rescued = [r for r in live if any((hh or {}).get("long_form_pieces") for hh in [(r.get("hyps") or {}).get("indicconformer")])]
        val = [r for r in live if st0(r) == "rejected" and r.get("checks_failed")]
        dec_rej = [r for r in live if st0(r) == "rejected" and not r.get("checks_failed")]
        dec_rev = [r for r in live if st0(r) == "review"]
        dec_acc = [r for r in live if st0(r) == "accepted"]
        fil = [r for r in rs if r["status"] == "filler"]
        final = {s: [r for r in rs if r["status"] == s] for s in ("accepted", "review", "filler", "rejected")}
        acc = final["accepted"]
        split = Counter()
        for r in acc:
            split[split_of.get(r["segment_id"], "?")] += r["duration"] / 3600
        flow = [
            {"stage": "segment", "in": [len(rs), h(rs)], "out": [["rejected", "too short (under 1 s)", len(seg), h(seg)]]},
            {"stage": "quality", "in": [len(rs) - len(seg), h(rs) - h(seg)],
             "out": [["rejected", "distorted, clipped or buried in noise", len(qual), h(qual)]]},
            {"stage": "lid", "in": [len(live), h(live)], "out": [],
             "note": f"{len(relab)} changed from the acoustic guess by the speaker's other turns or MMS adapter re-scoring" if relab else ""},
            {"stage": "asr", "in": [len(live), h(live)], "out": [],
             "note": "; ".join(x for x in [
                 (f"Whisper / Qwen3-ASR ran on only {sum(1 for r in live if r.get('asr_tier') == 2)} segments "
                  f"({h([r for r in live if r.get('asr_tier') == 2]):.2f} h) the cheap tier could not settle")
                 if any(r.get("asr_tier") for r in live) else "",
                 f"{len(rescued)} long segments decoded again in pieces" if rescued else ""] if x)},
            {"stage": "validate", "in": [len(live), h(live)],
             "out": [["rejected", "failed a hard check (rate, script, loops)", len(val), h(val)]]},
            {"stage": "decide", "in": [len(live) - len(val), h(live) - h(val)],
             "out": [["review", "uncertain: a person decides", len(dec_rev), h(dec_rev)],
                     ["rejected", "low confidence", len(dec_rej), h(dec_rej)]]},
            {"stage": "fillers", "in": [len(dec_acc), h(dec_acc)],
             "out": [["filler", "taken back: filler or backchannel, kept apart", len(fil), h(fil)]],
             "note": f"takes {sum(1 for r in fil if r['status_before_filler'] == 'rejected')} back from rejected and "
                     f"{sum(1 for r in fil if r['status_before_filler'] == 'review')} from review" if fil else ""},
            {"stage": "export", "in": [len(acc), h(acc)], "out": [],
             "note": " · ".join(f"{s} {split.get(s, 0) * 60:.1f} min" for s in ("train", "dev", "test"))},
        ]
        reasons = {s: Counter(x for r in final[s] for x in (r.get("decision_reasons") or [])[:1 if s == "rejected" else 9])
                   .most_common(6) for s in ("review", "rejected")}
        out[lang] = {
            "n": len(rs), "hours": h(rs), "flow": flow,
            "final": {s: [len(v), h(v)] for s, v in final.items()},
            "writers": Counter(r.get("text_source") for r in acc).most_common(),
            "reasons": reasons,
            "fillers": Counter(r["text"] for r in fil).most_common(8),
            "speakers": len({r.get("speaker_global") for r in acc}),
        }
    return out


def build(cfg, rows, out_dir: Path):
    out_dir = Path(out_dir)
    man = cfg.p("output_dir") / "manifest.jsonl"
    split_of = {}
    if man.exists():
        for line in open(man, encoding="utf-8"):
            r = json.loads(line)
            split_of[r["segment_id"]] = r.get("split")
    fleurs_path = ROOT / "experiments" / "fleurs" / "results.json"
    fleurs = json.loads(fleurs_path.read_text()) if fleurs_path.exists() else {}
    wer = {l: {m: v.get("wer_no_digits") for m, v in d.items()} for l, d in fleurs.items()}
    langs = list(cfg["lid"]["languages"])
    st = stats(rows, split_of)
    data = {
        "langs": [{"code": l, "name": LANG_NAMES.get(l, l), "script": (cfg["text"].get("scripts") or {}).get(l, ""),
                   "routing": routing(cfg, l), "wer": wer.get(l, {}), "hours": st.get(l, {}).get("hours", 0),
                   "accepted_h": st.get(l, {}).get("final", {}).get("accepted", [0, 0])[1]} for l in langs],
        "stats": st, "models": MODELS, "model_order": MODEL_ORDER,
        "lid": {m: v.get("weight") for m, v in cfg["lid"]["models"].items()},
        "thresholds": {"accept": cfg["decide"]["accept_score"], "review": cfg["decide"]["review_score"],
                       "min_sec": cfg["segmentation"]["min_sec"], "max_sec": cfg["segmentation"]["max_sec"]},
        "run": cfg["run"]["name"],
    }
    html = PAGE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    (out_dir / "pipeline.html").write_text(html, encoding="utf-8")
    routing_png(data, out_dir / "pipeline_routing.png")
    index_page(cfg.p("output_dir"))
    return out_dir / "pipeline.html"


ROLE_STYLE = {"writer": ("writes", "#1f9d55"), "alt_writer": ("writes if\nothers agree", "#8fd19e"),
              "checker": ("checks", "#7aa6e0"), "family_checker": ("checks\n(same family)", "#c7d7ef"),
              "none": ("—", "#f1f0ec")}


def routing_png(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    langs = sorted(data["langs"], key=lambda l: (-l["hours"], l["code"]))
    models = data["model_order"]
    fig, ax = plt.subplots(figsize=(8.6, 0.34 * len(langs) + 1.3))
    for i, l in enumerate(langs):
        for j, m in enumerate(models):
            role = l["routing"]["roles"][m]
            label, color = ROLE_STYLE[role]
            ax.add_patch(Rectangle((j, i), 0.96, 0.9, color=color))
            w = l["wer"].get(m)
            txt = label.replace("\n", " ") + (" if unsure" if m in l["routing"].get("escalated", []) else "") \
                + (f" · {w * 100:.0f}%" if w is not None and role != "none" else "")
            ax.text(j + 0.48, i + 0.45, txt, ha="center", va="center", fontsize=6.6,
                    color="#fff" if role == "writer" else "#222")
    ax.set_xlim(0, len(models))
    ax.set_ylim(len(langs), 0)
    ax.set_xticks([j + 0.48 for j in range(len(models))])
    ax.set_xticklabels([data["models"][m]["name"] for m in models], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.45 for i in range(len(langs))])
    ax.set_yticklabels([f"{l['name']} ({l['code']})" + (("  " + (f"{l['hours']:.2f} h" if l["hours"] >= 0.1 else f"{l['hours'] * 60:.1f} min")) if l["hours"] else "") for l in langs],
                       fontsize=7.2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.text(0.01, 0.005, "Which model writes and which checks, per language. % = word error rate on FLEURS "
             "(read speech, 50 clips). Hours = speech in this corpus.", fontsize=6.6, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def index_page(out: Path):
    """A landing page for the output folder: every page a reviewer can open."""
    review = sorted(p.name for p in (out / "review").glob("*.html")) if (out / "review").exists() else []
    links = [("report/pipeline.html", "Pipeline map", "Every stage, every branch, and which model hears each language. Has a language selector."),
             ("report/report.md", "Run report", "Where every second of input went, with charts.")]
    if (out / "explainer.html").exists():
        links.insert(0, ("explainer.html", "Start here: the pipeline explained simply",
                         "For someone new to speech AI: the 9 steps with everyday examples and real clips you can play."))
    for name in review:
        if name.startswith("clip_explorer_"):
            links.append((f"review/{name}", f"Clip explorer: {name[14:-5]}",
                          "Listen to a recording with every clip marked accepted, needs a human, filler or rejected; correct them in place."))
        elif name == "audit.html":
            links.append(("review/audit.html", "Blind audit", "Rate a random sample without seeing the pipeline's verdict: the real error rate."))
        elif name == "queue.html":
            links.append(("review/queue.html", "Review queue", "The clips that need a person, most useful first."))
    items = "".join(f'<a class="c" href="{h}"><b>{t}</b><span>{d}</span></a>' for h, t, d in links)
    (out / "index.html").write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ASR curation: output</title>
<style>body{{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;color:#1d1d1f;background:#f7f6f3}}
h1{{font-size:22px;margin:0 0 4px}}p{{color:#6b6b70;margin:0 0 22px}}.c{{display:block;background:#fff;border:1px solid #e4e2dd;border-radius:10px;padding:14px 16px;margin:10px 0;text-decoration:none;color:inherit}}
.c:hover{{border-color:#1f9d55}}.c b{{display:block}}.c span{{color:#6b6b70;font-size:14px}}
@media (prefers-color-scheme:dark){{body{{background:#161617;color:#eee}}.c{{background:#202022;border-color:#333}}p,.c span{{color:#a0a0a6}}}}</style></head>
<body><h1>ASR curation pipeline: output</h1><p>Pages for this run. Data: <code>manifest.jsonl</code>, <code>languages/&lt;lang&gt;/</code>, <code>fillers/</code>, <code>review/</code>.</p>{items}</body></html>""",
                                  encoding="utf-8")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pipeline map: which model hears which language</title>
<style>
:root{--bg:#f7f6f3;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e4e2dd;--acc:#1f9d55;--rev:#d99a00;--rej:#d64545;--fil:#7c6bd6;
--wr:#1f9d55;--alt:#8fd19e;--chk:#7aa6e0;--fam:#c7d7ef;--none:#f1f0ec;--pipe:#cfe8d8}
@media (prefers-color-scheme:dark){:root{--bg:#161617;--card:#202022;--ink:#ececee;--mute:#a0a0a6;--line:#34343a;--none:#2a2a2e;--fam:#3a4a63;--alt:#2f6b45;--pipe:#24432f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:22px 20px 60px}
h1{font-size:22px;margin:0}h2{font-size:16px;margin:0 0 10px}.mute{color:var(--mute)}
.top{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end;justify-content:space-between;margin-bottom:14px}
select{font:inherit;padding:7px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);min-width:220px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 18px}.chip{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:999px;padding:4px 11px;cursor:pointer;font:inherit;font-size:13px}
.chip.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.grid{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:16px}@media (max-width:900px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
.stage{display:grid;grid-template-columns:minmax(170px,210px) 74px 1fr;gap:10px;align-items:stretch}
.sbox{border:1px solid var(--line);border-radius:10px;padding:8px 10px;background:var(--card)}
.sbox b{display:block}.sbox small{color:var(--mute);display:block;line-height:1.35}
.sbox .mods{margin-top:5px;display:flex;flex-wrap:wrap;gap:4px}.tag{font-size:11px;border-radius:5px;padding:1px 6px;background:var(--none);color:var(--ink)}
.tag.writer{background:var(--wr);color:#fff}.tag.alt_writer{background:var(--alt)}.tag.checker{background:var(--chk);color:#fff}.tag.family_checker{background:var(--fam)}
.pipe{position:relative;display:flex;justify-content:center;min-height:54px}.pipe i{display:block;background:var(--acc);opacity:.85;border-radius:3px;min-width:3px;transition:width .35s}
.pipe span{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);font-size:11px;font-weight:600;background:var(--card);padding:0 4px;border-radius:4px;white-space:nowrap}
.br{display:flex;flex-direction:column;justify-content:center;gap:4px}
.out{display:flex;align-items:center;gap:8px;font-size:13px}.out .arr{flex:none;width:26px;height:2px;background:var(--line);position:relative}
.out .arr:after{content:"";position:absolute;right:-1px;top:-4px;border:5px solid transparent;border-left-color:var(--line)}
.out .bar{height:12px;border-radius:3px;min-width:3px}.out.zero{opacity:.45}
.note{font-size:12px;color:var(--mute)}.conn{height:10px}
.rej{background:var(--rej)}.rev{background:var(--rev)}.fil{background:var(--fil)}.acc{background:var(--acc)}
.route .row{display:grid;grid-template-columns:118px 1fr;gap:10px;padding:9px 0;border-top:1px solid var(--line)}.route .row:first-child{border-top:0}
.mrow{display:flex;align-items:center;gap:8px;margin:3px 0}.mrow .nm{min-width:150px}.mrow .w{flex:1;height:8px;background:var(--none);border-radius:4px;position:relative;max-width:200px}
.mrow .w i{position:absolute;left:0;top:0;bottom:0;border-radius:4px;background:var(--chk)}.mrow .pct{font-size:12px;width:80px;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
.k{font-size:12px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em;padding-top:2px}
.outcome{display:flex;height:22px;border-radius:6px;overflow:hidden;margin:6px 0 8px}.outcome div{transition:flex .35s}
.leg{display:flex;flex-wrap:wrap;gap:12px;font-size:12px}.leg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{padding:5px 6px;border-bottom:1px solid var(--line);text-align:center}th:first-child,td:first-child{text-align:left}
td.r{border-radius:0;font-size:11.5px}tr.sel td{outline:2px solid var(--ink);outline-offset:-2px}tbody tr{cursor:pointer}tbody tr:hover td:first-child{text-decoration:underline}
.small{font-size:12.5px}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:640px){.two{grid-template-columns:1fr}.stage{grid-template-columns:1fr 64px}.br{grid-column:1/-1}}
.empty{padding:10px;border:1px dashed var(--line);border-radius:8px;color:var(--mute);font-size:13px}
</style></head><body><div class="wrap">
<div class="top"><div><h1>Pipeline map</h1><div class="mute">How raw call recordings become a training set, and which model hears each language. Run: <span id="run"></span></div></div>
<label class="mute small">Language<br><select id="sel"></select></label></div>
<div class="chips" id="chips"></div>
<div class="grid">
 <div class="card"><h2 id="flowTitle">Stage flow</h2><div class="note" style="margin-bottom:10px">Bar width = hours of speech still flowing. Branches leave at the stage that decided them.</div><div id="flow"></div></div>
 <div style="display:flex;flex-direction:column;gap:16px">
  <div class="card route"><h2 id="routeTitle">Model routing</h2><div id="route"></div></div>
  <div class="card"><h2>Outcome</h2><div id="outcome"></div></div>
 </div>
</div>
<div class="card" style="margin-top:16px"><h2>All languages × models</h2>
<div class="note" style="margin-bottom:8px">Click a row to select it. % = word error rate on FLEURS (read speech, 50 test clips per language; lower is better). Languages without FLEURS scores were not benchmarked.</div>
<div class="leg" style="margin-bottom:8px"><span><i style="background:var(--wr)"></i>Writes the transcript</span><span><i style="background:var(--alt)"></i>Writes only if the other models agree with it, not with the main writer</span><span><i style="background:var(--chk)"></i>Checks</span><span><i style="background:var(--fam)"></i>Checks, but same family as the writer: never confirms it</span><span><i style="background:var(--none);border:1px solid var(--line)"></i>Cannot hear this language</span></div>
<div style="overflow-x:auto"><table id="matrix"></table></div></div>
</div>
<script>
const D=/*DATA*/null;
const $=id=>document.getElementById(id);
const STAGE={segment:['Segment','Silero VAD finds speech; ECAPA voice clustering (1.5 s windows) splits speakers on mono calls, the channel does on stereo; cross-talk cut; 1–30 s pieces'],
quality:['Quality','DNSMOS P.835 speech quality, SNR, clipping. Noisy but clear speech is kept and tagged'],
lid:['Language ID','MMS-LID-256 (weight '+(D.lid.mms??1)+') + VoxLingua107 (weight '+(D.lid.voxlingua??.6)+') + the speaker\'s other turns, limited to 23 languages; ambiguous clips re-scored by MMS language adapters'],
asr:['Transcribe','Every model that can hear the language decodes it'],
validate:['Validate','Right script? Loops? Speaking rate? Does MMS forced alignment support the text? Do independent models agree beyond chance? Indic-Transcribe casts a 4th language vote; on mono calls NVIDIA Sortformer re-checks who is speaking and flags overlap'],
decide:['Decide','Score from agreement, alignment, quality; accept ≥ '+D.thresholds.accept+', review ≥ '+D.thresholds.review+'; same-family models count once; a person\'s decision always wins'],
fillers:['Fillers','"hmm", "aa", "haan", "accha", "ok"… found by a lexicon over romanized text; clips under 1 s get a quick IndicConformer pass first'],
export:['Export','Speaker-disjoint train/dev/test; one folder per language; NeMo manifests; fillers/ and review/ kept apart']};
const OUT={rejected:'rej',review:'rev',filler:'fil'};
const ROLE={writer:'writes',alt_writer:'writes if others agree',checker:'checks',family_checker:'checks · same family',none:'—'};
const fmtH=h=>h>=1?h.toFixed(2)+' h':(h*60).toFixed(1)+' min';
const name=c=>c==='all'?'All languages':c==='unknown'?'No language (too short to tell)':(D.langs.find(l=>l.code===c)||{name:c}).name;
$('run').textContent=D.run;
const present=D.langs.filter(l=>l.hours>0).sort((a,b)=>b.hours-a.hours), absent=D.langs.filter(l=>!l.hours);
$('sel').innerHTML='<option value="all">All languages</option><optgroup label="In this corpus">'+present.map(l=>`<option value="${l.code}">${l.name} (${l.code}) · ${fmtH(l.hours)}</option>`).join('')+
'</optgroup><optgroup label="Supported, not in this corpus">'+absent.map(l=>`<option value="${l.code}">${l.name} (${l.code})</option>`).join('')+'</optgroup>';
$('chips').innerHTML=['all',...present.slice(0,9).map(l=>l.code)].map(c=>`<button class="chip" data-c="${c}">${c==='all'?'All':name(c)}</button>`).join('');
$('chips').onclick=e=>{const c=e.target.dataset.c;if(c)show(c)};$('sel').onchange=e=>show(e.target.value);

function modelsFor(stage,L){
 if(stage==='asr'||stage==='validate'){if(!L)return '<span class="tag">writer per language: see routing</span>';
  const r=L.routing.roles;return D.model_order.filter(m=>r[m]!=='none').map(m=>`<span class="tag ${r[m]}">${D.models[m].name}</span>`).join('');}
 if(stage==='fillers')return '<span class="tag">lexicon, 23 languages</span><span class="tag writer">IndicConformer (quick)</span>';
 if(stage==='lid')return '<span class="tag">MMS-LID-256</span><span class="tag">VoxLingua107</span><span class="tag">speaker prior</span>';
 if(stage==='segment')return '<span class="tag">Silero VAD</span><span class="tag">ECAPA clustering</span>';
 if(stage==='quality')return '<span class="tag">DNSMOS P.835</span>';return '';}

function flow(c){const S=D.stats[c];const L=D.langs.find(l=>l.code===c);
 $('flowTitle').textContent='Stage flow · '+name(c);
 if(!S){$('flow').innerHTML=`<div class="empty">No audio in this corpus was identified as ${name(c)}. The routing on the right is what would run if it were: the pipeline supports all 23 languages.</div>`;return;}
 const max=S.hours||1;let h='';
 S.flow.forEach((f,i)=>{const [t,d]=STAGE[f.stage];const w=Math.max(4,Math.round(86*f.in[1]/max));
  h+=`<div class="stage"><div class="sbox"><b>${i+1}. ${t}</b><small>${d}</small><div class="mods">${modelsFor(f.stage,L)}</div></div>
  <div class="pipe"><i style="width:${w}%"></i><span>${fmtH(f.in[1])}</span></div><div class="br">`+
  f.out.map(o=>`<div class="out${o[2]?'':' zero'}"><div class="arr"></div><div class="bar ${OUT[o[0]]}" style="width:${Math.max(3,Math.round(120*o[3]/max))}px;flex:none"></div><span><b>${o[2]}</b> ${o[1]} · ${fmtH(o[3])}</span></div>`).join('')+
  (f.note?`<div class="note">${f.note}</div>`:'')+(f.stage==='export'?`<div class="out"><div class="arr"></div><div class="bar acc" style="width:${Math.max(3,Math.round(120*f.in[1]/max))}px;flex:none"></div><span><b>${S.final.accepted[0]}</b> accepted into the dataset · ${S.speakers} speakers</span></div>`:'')+
  `</div></div><div class="conn"></div>`;});
 $('flow').innerHTML=h;}

function route(c){const L=D.langs.find(l=>l.code===c);
 if(!L){$('routeTitle').textContent='Model routing · all languages';
  const by={};D.langs.forEach(l=>{const w=l.routing.writers[0];(by[w]=by[w]||[]).push(l.name)});
  $('route').innerHTML=`<div class="row"><div class="k">Language ID</div><div>MMS-LID-256 + VoxLingua107 + the speaker's other turns, limited to 23 languages. Ambiguous clips: MMS language adapters re-score the audio; Indic-Transcribe adds a 4th vote after transcription.</div></div>`+
  Object.entries(by).map(([m,ls])=>`<div class="row"><div class="k">${D.models[m].name} writes</div><div>${ls.length} language${ls.length>1?'s':''}: ${ls.join(', ')}</div></div>`).join('')+
  `<div class="row"><div class="k">Checks only</div><div>Indic-Transcribe-core (most accurate on FLEURS, but its licence makes models trained on its text derivatives). Same family as IndicConformer, so it never confirms IndicConformer's text.</div></div>
  <div class="row"><div class="k">Choose a language</div><div class="mute">Pick one above to see its exact panel and measured error rates.</div></div>`;return;}
 $('routeTitle').textContent='Model routing · '+L.name+(L.script?' ('+L.script+' script)':'');
 const r=L.routing.roles, ws=L.routing.writers;
 const mrow=m=>{const w=L.wer[m];return `<div class="mrow"><span class="nm"><span class="tag ${r[m]}">${ROLE[r[m]]}${(L.routing.escalated||[]).includes(m)?' · only if unsure':''}</span> ${D.models[m].name}</span><span class="w">${w!=null?`<i style="width:${Math.min(100,w*100)}%;background:var(--${r[m]==='writer'?'wr':r[m]==='alt_writer'?'alt':'chk'})"></i>`:''}</span><span class="pct">${w!=null?(w*100).toFixed(1)+'% WER':'not tested'}</span></div>`};
 const chk=D.model_order.filter(m=>r[m]==='checker'||r[m]==='family_checker'), no=D.model_order.filter(m=>r[m]==='none');
 const wrote=(D.stats[c]||{}).writers||[];const tot=wrote.reduce((a,b)=>a+b[1],0);
 $('route').innerHTML=`<div class="row"><div class="k">Language ID</div><div class="small">MMS-LID-256 + VoxLingua107 + speaker prior${['hi','ur'].includes(c)?'. Hindi and Urdu are one spoken language (Hindustani): a split vote between them goes to a person, who picks the script':''}.</div></div>
 <div class="row"><div class="k">Writes</div><div>${ws.length?mrow(ws[0]):'—'}<div class="note">${ws.length?D.models[ws[0]].what+' · '+D.models[ws[0]].licence:''}</div></div></div>
 ${ws.length>1?`<div class="row"><div class="k">Can also write</div><div>${ws.slice(1).map(mrow).join('')}<div class="note">Only when the other models agree with it and not with ${D.models[ws[0]].name}.</div></div></div>`:''}
 <div class="row"><div class="k">Checks</div><div>${chk.map(mrow).join('')||'—'}${r.indictranscribe==='family_checker'?'<div class="note">Indic-Transcribe agrees with IndicConformer almost word for word (same training data), so its agreement is not counted as a second opinion.</div>':''}</div></div>
 ${no.length?`<div class="row"><div class="k">Cannot hear it</div><div class="small mute">${no.map(m=>D.models[m].name).join(', ')}</div></div>`:''}
 <div class="row"><div class="k">Accepted text written by</div><div class="small">${tot?wrote.map(([m,n])=>`${(D.models[m]||{name:m}).name} <b>${n}</b> (${Math.round(100*n/tot)}%)`).join(' · '):'<span class="mute">no accepted segments</span>'}</div></div>`;}

function outcome(c){const S=D.stats[c];if(!S){$('outcome').innerHTML='<div class="empty">No segments.</div>';return;}
 const F=S.final, ord=[['accepted','acc','Accepted'],['review','rev','Needs a human'],['filler','fil','Filler / backchannel'],['rejected','rej','Rejected']];
 const R=(k,arr)=>arr.length?arr.map(([x,n])=>`<div>${x.replace(/_/g,' ')} <b>${n}</b></div>`).join(''):'<div class="mute">none</div>';
 $('outcome').innerHTML=`<div class="outcome">${ord.map(([s,cl])=>`<div class="${cl}" style="flex:${F[s][1]||0.00001}" title="${s}"></div>`).join('')}</div>
 <div class="leg">${ord.map(([s,cl,t])=>`<span><i class="${cl}"></i>${t}: <b>${fmtH(F[s][1])}</b> (${F[s][0]})</span>`).join('')}</div>
 <div class="two small" style="margin-top:12px"><div><div class="k">Why review</div>${R('review',S.reasons.review)}</div><div><div class="k">Why rejected (main reason)</div>${R('rejected',S.reasons.rejected)}</div></div>
 ${S.fillers.length?`<div class="small" style="margin-top:10px"><div class="k">Fillers kept apart</div>${S.fillers.map(([t,n])=>`<span class="tag" style="margin:2px">${t} ×${n}</span>`).join('')}</div>`:''}`;}

function matrix(c){const rows=[...present,...absent];
 const col={writer:'var(--wr)',alt_writer:'var(--alt)',checker:'var(--chk)',family_checker:'var(--fam)',none:'var(--none)'};
 $('matrix').innerHTML='<thead><tr><th>Language</th><th>Speech here</th>'+D.model_order.map(m=>`<th>${D.models[m].name}</th>`).join('')+'</tr></thead><tbody>'+
 rows.map(l=>`<tr data-c="${l.code}" class="${l.code===c?'sel':''}"><td>${l.name} <span class="mute">${l.code}</span></td><td>${l.hours?fmtH(l.hours):'<span class="mute">—</span>'}</td>`+
 D.model_order.map(m=>{const ro=l.routing.roles[m],w=l.wer[m];return `<td class="r" style="background:${col[ro]};color:${ro==='writer'||ro==='checker'?'#fff':'inherit'}">${ROLE[ro]}${(l.routing.escalated||[]).includes(m)?' if unsure':''}${w!=null&&ro!=='none'?'<br><b>'+(w*100).toFixed(1)+'%</b>':''}</td>`}).join('')+'</tr>').join('')+'</tbody>';
 $('matrix').querySelectorAll('tbody tr').forEach(tr=>tr.onclick=()=>{show(tr.dataset.c);window.scrollTo({top:0,behavior:'smooth'})});}

function show(c){$('sel').value=c;document.querySelectorAll('.chip').forEach(b=>b.classList.toggle('on',b.dataset.c===c));
 flow(c);route(c);outcome(c);matrix(c);history.replaceState(null,'','#'+c);}
show(location.hash.slice(1)&&(D.stats[location.hash.slice(1)]||D.langs.some(l=>l.code===location.hash.slice(1)))?location.hash.slice(1):'all');
</script></body></html>"""
