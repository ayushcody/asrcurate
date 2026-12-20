"""One recording, every decision: a self-contained page that plays a stretch of a recording
with each segment marked accepted / review / rejected, its transcript, the other models'
transcripts and the plain-language reason for the decision.

    python tools/clip_explorer.py --recording audio_033 --start 770 --minutes 6

Each clip also has a correction panel (open on the clips that need a human): approve,
approve with an edited transcript or another language, mark wrong / not speech. Decisions
stay in the browser and download as labels_explorer_<recording>.json, the same format as
the review and audit pages; `tools/apply_labels.py` feeds them back into the dataset.
For clips whose language is in doubt, the page carries IndicConformer's transcript in
each other likely language, so switching Hindi <-> Urdu swaps the script without retyping.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_NAMES = {"indicconformer": "IndicConformer", "indictranscribe": "Indic-Transcribe", "mms": "MMS",
               "whisper": "Whisper", "qwen": "Qwen3-ASR"}
LANG_NAMES = {"hi": "Hindi", "ur": "Urdu", "mr": "Marathi", "pa": "Punjabi", "gu": "Gujarati", "kn": "Kannada",
              "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "en": "English", "sd": "Sindhi", "ne": "Nepali",
              "as": "Assamese", "ml": "Malayalam"}
REASONS = {
    "too_short": "Shorter than 1 second: too little speech to transcribe or check.",
    "speaker_mixed": "A second diarizer (NVIDIA Sortformer) hears a different person for over 20% of this clip: it probably spans a turn change, so one transcript mixes two speakers.",
    "overlap_detected": "A second diarizer (NVIDIA Sortformer) hears two people talking at once for over 10% of this clip.",
    "overlapped_speech": "Two people talk at once for more than 10% of it.",
    "distorted_speech": "The voice itself is distorted (speech-quality score below the bar), not just noisy.",
    "low_snr": "Speech barely louder than the background noise.",
    "clipping": "The recording is clipped (too loud, waveform cut off).",
    "implausible_speaking_rate": "The transcript has far more or far fewer letters than this much speech can hold: words are probably invented or missing.",
    "low_confidence_score": "Overall confidence below 0.40.",
    "empty_transcript": "No model heard any words.",
    "text_outside_acoustic_vocab": "The text uses characters the acoustic checker cannot recognise.",
    "lid_ctc_conflict": "The language heard in the audio and the language that best fits the transcript disagree.",
    "lid_models_disagree": "The language detectors disagree with each other.",
    "lid_uncertain": "The winning language had low confidence.",
    "lid_checker_disagrees": "Indic-Transcribe's own language check is confident it is a different language.",
    "agreement_above_accept_threshold": "The other models' transcripts differ from it by more than 25% of the sounds.",
    "score_in_review_band": "Confidence between 0.40 and 0.75: not sure enough to accept automatically.",
    "speaking_rate_outlier": "Unusually fast or slow for this speaker: a sign of missing or extra words.",
    "digits_need_verbalization": "Contains digits that should be written out as words.",
    "agreement_near_chance": "So short that two models could agree by coincidence.",
    "partially_verified": "Only part of the transcript could be checked by another model.",
    "code_mixed_latin": "Mixes in English words in Latin script.",
    "whisper_low_confidence": "Whisper was unsure of its own output.",
    "verifier_unusable": "The checking models' output was unusable.",
    "single_model_only": "Only one model family could transcribe it, so nothing independent confirms it.",
}
STAGES = {"segment": "cutting the call into clips", "quality": "the audio-quality check",
          "validate": "the transcript checks", "decide": "the final decision"}


def alternatives(cands, cfg_path: Path):
    """IndicConformer transcripts of each candidate clip in its other likely languages.
    cands: [(segment_row, [lang, ...])] -> {segment_id: {lang: text}}"""
    if not cands:
        return {}
    import importlib.util
    import torch
    from huggingface_hub import snapshot_download
    from asrcurate.common import load_audio, load_config
    from asrcurate.textnorm import clean
    c = load_config(cfg_path)["asr"]["indicconformer"]
    loc = Path(snapshot_download(c["model"], revision=c["revision"]))
    if not hasattr(torch.jit, "load"):
        from torch.jit._serialization import load as _jit_load
        torch.jit.load = _jit_load
    spec = importlib.util.spec_from_file_location("indicconformer_onnx", loc / "model_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    model = mod.IndicASRModel(mod.IndicASRConfig(ts_folder=str(loc), FRAME_DURATION_MS=0.08))
    out = {}
    for r, langs in cands:
        wav = load_audio(ROOT / "data/work" / r["audio_path"], start=r["start"], end=r["end"])
        for lang in langs:
            with torch.no_grad():
                t = model(torch.from_numpy(wav)[None], lang, c["decoding"])
            out.setdefault(r["segment_id"], {})[lang] = clean(t if isinstance(t, str) else t[0])
    return out


def mp3_b64(src: Path, start: float, dur: float) -> str:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start}", "-t", f"{dur}", "-i", str(src), "-ac", "1",
           "-ar", "22050", "-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3", "-"]
    return base64.b64encode(subprocess.run(cmd, check=True, capture_output=True).stdout).decode()


def explain(r) -> dict:
    st, reasons = r["status"], r.get("decision_reasons") or []
    if st == "filler":
        kind = r.get("filler_type", "filler")
        what = ("a backchannel: a short \"yes / okay / right\" to keep the conversation going" if kind == "backchannel"
                else "a filler sound (\"hmm\", \"aa\", \"um\") with no words")
        was = r.get("status_before_filler")
        why_was = ", ".join(REASONS.get(x, x.replace("_", " ")).rstrip(".").lower() for x in r.get("reasons_before_filler") or [])
        ev = {"quick_decode": "Identified by a quick IndicConformer pass in the speaker's language (one model, unverified).",
              "two_models": "Two models independently heard a filler or backchannel.",
              "verified": "Verified by the model panel."}.get(r.get("filler_evidence"), "")
        return {"why": [f"This is {what}. It is real speech, so it is kept, in its own folder (fillers/), "
                        "instead of being thrown away or mixed into the ASR training set.",
                        f"Without the filler check it would have been {was}" + (f" ({why_was})." if why_was else "."), ev]}
    if r.get("human_verified"):
        was = [REASONS.get(x, x.replace("_", " ")) for x in (r.get("machine_reasons") or [])]
        did = {"correct": "approved it as written", "minor": "approved it with corrections",
               "wrong": "marked the transcript wrong", "not_speech": "marked it as not speech",
               "wrong_language": "marked the language wrong"}.get(r.get("human_verdict"), "decided")
        lang = next((x for x in reasons if x.startswith("human_lang_")), None)
        lines = [f"A person listened and {did}"
                 + (f", changing the language from {LANG_NAMES.get(lang.split('_')[2], lang.split('_')[2])} to "
                    f"{LANG_NAMES.get(lang.split('_')[4], lang.split('_')[4])}" if lang else "") + ".",
                 f"The machine had marked it {r.get('machine_status')}" + (": " + " ".join(was) if was else ".")]
        return {"why": lines}
    lines = [REASONS.get(x, x.replace("_", " ")) for x in reasons]
    top = {l for l, _ in (r.get("lang_top3") or [])} | set((r.get("lang_by_model") or {}).values())
    script = (r.get("script") or {}).get("dominant") if isinstance(r.get("script"), dict) else r.get("script")
    if st == "review" and r.get("lang") in ("ur", "hi") and {"hi", "ur"} <= top | {r.get("lang")} and script == "Arabic":
        lines.insert(0, "Spoken Hindustani: Hindi and Urdu sound the same. The detectors split between them and "
                        "the transcript came out in Urdu script, so a person decides the label and script.")
    if st == "accepted":
        jv, js = r.get("jury_votes") or 0, r.get("jury_size") or 0
        ag = r.get("agreement")
        lines = [f"{jv} independent model famil{'y' if jv == 1 else 'ies'} heard the same words"
                 + ("" if ag is None else " (the closest matched it exactly)" if ag < 0.005
                    else f" (the closest differs in only {ag:.0%} of the sounds)") + ".",
                 f"Confidence {r.get('quality_score', 0):.2f}, above the 0.75 bar, and no check failed."]
    elif st == "rejected" and r.get("fail_stage") in ("segment", "quality"):
        lines.append(f"Removed at {STAGES[r['fail_stage']]}, before any transcript was made.")
    return {"why": lines}


def live_turns(recording, rec, spk_label, t0, t1):
    """NVIDIA Streaming Sortformer's real-time output (1 s latency) for the excerpt, with its
    speakers mapped onto this page's Speaker A/B by overlap, or None if it was not run."""
    p = ROOT / "data/work/diar/sortformer_1s" / f"{recording}.rttm"
    if not p.exists():
        return None
    from collections import Counter, defaultdict
    from asrcurate.speakercheck import FR, activity, read_rttm
    m, labs = activity(read_rttm(p), 0.05)
    ov = defaultdict(Counter)
    for r in rec:
        a_, b_ = int(r["start"] / FR), min(m.shape[1], int(r["end"] / FR))
        if r.get("speaker_local") in spk_label and b_ > a_:
            for k, lab in enumerate(labs):
                ov[lab][spk_label[r["speaker_local"]]] += int(m[k, a_:b_].sum())
    name = {lab: (ov[lab].most_common(1)[0][0] if ov[lab] else f"Speaker {lab}") for lab in labs}
    out = []
    for k, lab in enumerate(labs):
        row = np.concatenate([[False], m[k], [False]]).astype(int)
        d = np.diff(row)
        for s0, e0 in zip(np.where(d == 1)[0] * FR, np.where(d == -1)[0] * FR):
            if e0 > t0 and s0 < t1:
                out.append({"s": round(max(s0, t0) - t0, 2), "e": round(min(e0, t1) - t0, 2), "spk": name[lab]})
    return {"latency": 1.04, "turns": sorted(out, key=lambda x: x["s"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", default="audio_033")
    ap.add_argument("--start", type=float, default=770.0, help="seconds into the recording")
    ap.add_argument("--minutes", type=float, default=6.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--no-alternatives", dest="alts", action="store_false",
                    help="skip decoding doubtful clips in their other likely languages")
    a = ap.parse_args()

    final = ROOT / "data/work/fillers/manifest.jsonl"
    rows = [json.loads(l) for l in open(final if final.exists() else ROOT / "data/work/decide/manifest.jsonl", encoding="utf-8")]
    rec = sorted((r for r in rows if r["segment_id"].split("__")[0] == a.recording), key=lambda r: r["start"])
    if not rec:
        sys.exit(f"no segments for {a.recording}")
    t0, t1 = a.start, a.start + a.minutes * 60
    full_end = max(r["end"] for r in rec)
    speakers = sorted({r.get("speaker_local") for r in rec if r.get("speaker_local")})
    spk_label = {s: f"Speaker {chr(65 + i)}" for i, s in enumerate(speakers)}

    from asrcurate.stages.asr import INDICCONFORMER_LANGS
    inwin = [r for r in rec if r["start"] >= t0 and r["end"] <= t1]
    cands = []
    for r in inwin:
        if r["status"] == "review" and r.get("text"):
            langs = [l for l, p in (r.get("lang_top3") or []) if p >= 0.05 and l != r.get("lang") and l in INDICCONFORMER_LANGS]
            if langs:
                cands.append((r, langs[:2]))
    alts = alternatives(cands, ROOT / a.config) if a.alts else {}

    segs = []
    for r in inwin:
        hyps = {k: v.get("text", "") for k, v in (r.get("hyps") or {}).items()}
        pc = r.get("phonetic_cer") or {}
        src = r.get("text_source")
        segs.append({
            "id": r["segment_id"], "s": round(r["start"] - t0, 3), "e": round(r["end"] - t0, 3),
            "dur": round(r["duration"], 2), "status": r["status"], "human": bool(r.get("human_verified")), "hverdict": r.get("human_verdict"),
            "spk": spk_label.get(r.get("speaker_local"), "Speaker ?"),
            "lang": LANG_NAMES.get(r.get("lang"), r.get("lang") or "—"), "lang_conf": r.get("lang_conf"),
            "lang_code": r.get("lang"),
            "options": ([{"code": r["lang"], "name": LANG_NAMES.get(r["lang"], r["lang"]), "text": r.get("text") or ""}] if r.get("lang") else [])
                       + [{"code": l, "name": LANG_NAMES.get(l, l), "text": t} for l, t in alts.get(r["segment_id"], {}).items()],
            "text": r.get("text"), "src": MODEL_NAMES.get(src, src),
            "score": r.get("quality_score"), "tier": r.get("quality_tier"),
            "witness": [{"model": MODEL_NAMES.get(k, k), "text": t,
                         "match": None if k == src or k not in pc else round(1 - pc[k], 3)}
                        for k, t in hyps.items() if k != src],
            **explain(r),
        })
    totals = {s: round(sum(x["e"] - x["s"] for x in segs if x["status"] == s), 1) for s in ("accepted", "review", "filler", "rejected")}
    overview = [{"s": round(r["start"], 2), "e": round(r["end"], 2), "status": r["status"]} for r in rec]
    full_tot = {s: round(sum(r["end"] - r["start"] for r in rec if r["status"] == s) / 60, 1) for s in ("accepted", "review", "filler", "rejected")}

    live = live_turns(a.recording, rec, spk_label, t0, t1)
    src_audio = ROOT / "data/work" / rec[0]["audio_path"]
    data = {"lang_names": LANG_NAMES, "recording": a.recording, "t0": t0, "len": round(t1 - t0, 2), "full_len": round(full_end, 1),
            "segments": segs, "totals": totals, "overview": overview, "full_totals": full_tot,
            "speakers": [spk_label[s] for s in speakers], "live": live,
            "main_lang": max(("Hindi", "Marathi", "Urdu"), key=lambda L: sum(x["dur"] for x in segs if x["lang"] == L))}
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False)).replace("__AUDIO__", mp3_b64(src_audio, t0, t1 - t0))
    out = Path(a.out) if a.out else ROOT / "data/output/review" / f"clip_explorer_{a.recording}.html"
    out.write_text(html, encoding="utf-8")
    c = {s: sum(x["status"] == s for x in segs) for s in ("accepted", "review", "filler", "rejected")}
    print(f"{len(segs)} segments {c} -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clip explorer</title>
<style>
:root{--bg:#f7f6f3;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e4e2dd;--acc:#1f9d55;--rev:#d99a00;--rej:#d64545;--fil:#7c6bd6;--sil:#d9d7d2;--accbg:#e9f6ee;--revbg:#fdf4dc;--rejbg:#fbeaea;--filbg:#efecfb}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--card:#202023;--ink:#ececee;--mute:#9a9aa2;--line:#34343a;--sil:#3a3a40;--accbg:#173323;--revbg:#3a2f12;--rejbg:#3b1b1b;--filbg:#26213f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:28px 20px 80px}
h1{font-size:22px;font-weight:600;margin:0 0 4px}.sub{color:var(--mute);margin:0 0 20px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:14px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--mute)}.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.split{display:flex;height:30px;border-radius:7px;overflow:hidden;margin:12px 0 8px;gap:2px}
.split div{display:flex;align-items:center;justify-content:center;color:#fff;font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden}
.nums{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px}.num b{display:block;font-size:20px;font-weight:600}.num span{font-size:12px;color:var(--mute)}
.lbl{font-size:12px;color:var(--mute);margin:0 0 6px;display:flex;justify-content:space-between}
.strip{position:relative;height:16px;background:var(--sil);border-radius:4px;overflow:hidden}
.strip .b{position:absolute;top:0;bottom:0}.strip .win{position:absolute;top:-2px;bottom:-2px;border:2px solid var(--ink);border-radius:4px;background:transparent}
.ctrl{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:6px 12px;cursor:pointer}
button:hover{border-color:var(--mute)}button.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.play{background:var(--ink);color:var(--bg);border-color:var(--ink);font-weight:600;min-width:120px}
.time{font-variant-numeric:tabular-nums;color:var(--mute);margin-left:auto}
.tl{position:relative;cursor:pointer;user-select:none}
.lane{position:relative;height:34px;margin-bottom:6px;background:repeating-linear-gradient(90deg,transparent 0 calc(100%/12 - 1px),var(--line) calc(100%/12 - 1px) calc(100%/12));border-radius:6px;background-color:color-mix(in srgb,var(--sil) 35%,transparent)}
.lane .name{position:absolute;left:-2px;top:-18px;font-size:11px;color:var(--mute)}
.lanes{padding-top:16px}
.live{position:relative;height:16px;margin:16px 0 4px;border-radius:5px;background:color-mix(in srgb,var(--sil) 35%,transparent)}
.live .name{position:absolute;left:-2px;top:-17px;font-size:11px;color:var(--mute);white-space:nowrap}
.live i{position:absolute;top:2px;bottom:2px;border-radius:3px;opacity:.9}
.sA{background:#3b82c4}.sB{background:#e07b39}.sC{background:#8e7cc3}.sD{background:#5aa469}
.liveread{font-size:13px;margin-top:6px;min-height:20px}.liveread b{display:inline-block;padding:1px 8px;border-radius:999px;color:#fff;margin-left:4px}
.seg{position:absolute;top:3px;bottom:3px;border-radius:4px;min-width:3px;transition:transform .1s,box-shadow .1s}
.seg:hover{transform:scaleY(1.15)}.seg.cur{box-shadow:0 0 0 2px var(--ink)}
.accepted{background:var(--acc)}.review{background:var(--rev)}.rejected{background:var(--rej)}.filler{background:var(--fil)}
.head{position:absolute;top:0;bottom:0;width:2px;background:var(--ink);pointer-events:none;left:0}
.ticks{display:flex;justify-content:space-between;font-size:11px;color:var(--mute);margin-top:2px}
.filters{display:flex;gap:6px;margin:18px 0 10px;flex-wrap:wrap}
.card{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--sil);border-radius:10px;padding:12px 14px;margin-bottom:10px;cursor:pointer}
.card.accepted{border-left-color:var(--acc);background:var(--card)}.card.review{border-left-color:var(--rev);background:var(--card)}.card.rejected{border-left-color:var(--rej);background:var(--card)}.card.filler{border-left-color:var(--fil);background:var(--card)}
.card.cur{outline:2px solid var(--ink)}
.top{display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:12px;color:var(--mute)}
.badge{font-size:11px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;padding:2px 8px;border-radius:999px;color:#fff}
.badge.accepted{background:var(--acc)}.badge.review{background:var(--rev)}.badge.rejected{background:var(--rej)}.badge.filler{background:var(--fil)}
.txt{font-size:18px;line-height:1.6;margin:8px 0 2px}.txt.none{font-size:14px;color:var(--mute);font-style:italic}
.by{font-size:12px;color:var(--mute)}
.why{margin:8px 0 0;padding:8px 10px;border-radius:7px;font-size:13px}
.why.accepted{background:var(--accbg)}.why.review{background:var(--revbg)}.why.rejected{background:var(--rejbg)}.why.filler{background:var(--filbg)}
.why ul{margin:0;padding-left:18px}
.meter{display:flex;flex-wrap:wrap;align-items:center;gap:8px;font-size:12px;color:var(--mute);margin-top:8px}
.bar{position:relative;flex:0 0 180px;height:8px;border-radius:4px;background:linear-gradient(90deg,var(--rej) 0 40%,var(--rev) 40% 75%,var(--acc) 75%);opacity:.35}
.dot{position:absolute;top:-3px;width:14px;height:14px;border-radius:50%;background:var(--ink);transform:translateX(-50%);border:2px solid var(--card)}
details{margin-top:8px}summary{font-size:12px;color:var(--mute);cursor:pointer}
.wit{display:grid;grid-template-columns:120px 64px 1fr;gap:4px 10px;font-size:13px;margin-top:6px;align-items:baseline}
.wit .m{color:var(--mute)}.wit .p{font-variant-numeric:tabular-nums;font-size:12px}.ok{color:var(--acc);font-weight:600}.no{color:var(--rej)}
.help{font-size:13px;color:var(--mute);margin:6px 0 0}
.human{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.human .prog{font-weight:600}.human .cmd{font:12px ui-monospace,Menlo,monospace;color:var(--mute);background:var(--bg);padding:3px 7px;border-radius:5px;user-select:all}
.act{margin-top:10px;border:1px dashed var(--line);border-radius:9px;padding:10px 12px;cursor:default}
.act summary{font-size:13px;color:var(--ink);font-weight:600}
.act .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0}
.act textarea{width:100%;min-height:58px;font:16px/1.5 inherit;font-family:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:7px;background:var(--bg);color:var(--ink);resize:vertical}
.act select{font:inherit;padding:5px 8px;border-radius:7px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
.act button.ap{border-color:var(--acc);color:var(--acc);font-weight:600}.act button.ap.on{background:var(--acc);color:#fff}
.act button.rj{border-color:var(--rej);color:var(--rej)}.act button.rj.on{background:var(--rej);color:#fff}
.act button.cj.on{background:var(--mute);color:#fff}
.mine{display:none;font-size:12px;font-weight:700;padding:2px 8px;border-radius:999px;background:var(--ink);color:var(--bg)}
.card.decided .mine{display:inline-block}
.seg.decided::after{content:"";position:absolute;inset:-3px;border:2px solid var(--ink);border-radius:5px}
.edited{font-size:12px;color:var(--rev);font-weight:600}
</style></head><body><div class="wrap">
<h1 id="title"></h1><p class="sub" id="sub"></p>

<div class="panel">
  <div class="legend"><span><i style="background:var(--acc)"></i>Accepted: goes into the training dataset</span><span><i style="background:var(--rev)"></i>Review: a person must listen</span><span><i style="background:var(--fil)"></i>Filler / backchannel: kept separately</span><span><i style="background:var(--rej)"></i>Rejected: dropped, with a reason</span><span><i style="background:var(--sil)"></i>No speech</span></div>
  <div class="split" id="split"></div>
  <div class="nums" id="nums"></div>
</div>

<div class="panel">
  <div class="lbl"><span id="fulllbl"></span><span id="fulltot"></span></div>
  <div class="strip" id="full"></div>
</div>

<div class="panel">
  <div class="ctrl">
    <button class="play" id="play">▶ Play excerpt</button>
    <span class="help">Click any coloured block or card to hear just that clip.</span>
    <span class="time" id="time">0:00</span>
  </div>
  <div class="tl" id="tl"><div class="lanes" id="lanes"></div><div id="livewrap"></div><div class="head" id="head"></div></div>
  <div id="liveread" class="liveread"></div>
  <div class="ticks" id="ticks"></div>
</div>

<div class="panel human">
  <span class="prog" id="hprog"></span>
  <button id="dl">⬇ Download my decisions</button><button id="reset">Reset</button>
  <span class="help" style="flex-basis:100%">Your decisions are saved in this browser. To put them into the dataset, download them, then run <span class="cmd" id="cmd"></span></span>
</div>
<div class="filters" id="filters"></div>
<div id="cards"></div>
<audio id="au" preload="auto" src="data:audio/mpeg;base64,__AUDIO__"></audio>
</div>
<script>
const D=__DATA__;
const $=id=>document.getElementById(id), au=$('au');
const fmt=t=>{t=Math.max(0,t);const m=Math.floor(t/60),s=Math.floor(t%60);return m+':'+String(s).padStart(2,'0')};
const abs=t=>fmt(D.t0+t);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const LBL={accepted:'Accepted',review:'Needs a human',filler:'Filler / backchannel',rejected:'Rejected'};
$('title').textContent=`One ${D.main_lang} phone call, every decision`;
$('sub').textContent=`Recording ${D.recording} · ${fmt(D.full_len)} long · this excerpt: ${abs(0)}–${abs(D.len)} (${Math.round(D.len/60)} min, ${D.segments.length} clips, ${D.speakers.length} speakers)`;

// split bar for the excerpt
const T=D.totals, sil=Math.max(0,D.len-T.accepted-T.review-T.filler-T.rejected);
const parts=[['accepted',T.accepted,'var(--acc)'],['review',T.review,'var(--rev)'],['filler',T.filler,'var(--fil)'],['rejected',T.rejected,'var(--rej)'],['silence',sil,'var(--sil)']];
$('split').innerHTML=parts.map(([k,v,c])=>`<div style="flex:${v};background:${c};${k==='silence'?'color:var(--mute)':''}">${v/D.len>0.06?Math.round(100*v/D.len)+'%':''}</div>`).join('');
const cnt=s=>D.segments.filter(x=>x.status===s).length;
$('nums').innerHTML=[['accepted','Accepted'],['review','Needs a human'],['filler','Filler / backchannel'],['rejected','Rejected']].map(([k,l])=>`<div class="num"><b style="color:var(--${k.slice(0,3)})">${T[k].toFixed(0)} s</b><span>${l} · ${cnt(k)} clips</span></div>`).join('')
 +`<div class="num"><b style="color:var(--mute)">${sil.toFixed(0)} s</b><span>No speech (pauses)</span></div>`;

// whole-recording strip
$('fulllbl').textContent=`Whole recording (${fmt(D.full_len)}): the box is the excerpt below`;
$('fulltot').textContent=`accepted ${D.full_totals.accepted} min · review ${D.full_totals.review} min · filler ${D.full_totals.filler} min · rejected ${D.full_totals.rejected} min`;
$('full').innerHTML=D.overview.map(o=>`<div class="b ${o.status}" style="left:${100*o.s/D.full_len}%;width:${Math.max(.08,100*(o.e-o.s)/D.full_len)}%"></div>`).join('')
 +`<div class="win" style="left:${100*D.t0/D.full_len}%;width:${100*D.len/D.full_len}%"></div>`;

// excerpt timeline, one lane per speaker
$('lanes').innerHTML=D.speakers.map(sp=>`<div class="lane"><span class="name">${sp}</span>`+
  D.segments.map((x,i)=>x.spk!==sp?'':`<div class="seg ${x.status}" data-i="${i}" title="${abs(x.s)} · ${LBL[x.status]}" style="left:${100*x.s/D.len}%;width:${100*(x.e-x.s)/D.len}%"></div>`).join('')+'</div>').join('');
// live lane: what a real-time diarizer (Sortformer, 1 s latency) outputs for the same audio
const spkClass=sp=>'s'+((sp.match(/Speaker ([A-D])/)||[,'D'])[1]);
if(D.live){$('livewrap').innerHTML=`<div class="live"><span class="name" title="NVIDIA Streaming Sortformer, ${D.live.latency} s behind real time">Live speakers · Sortformer, ${D.live.latency} s behind</span>`+
  D.live.turns.map(t=>`<i class="${spkClass(t.spk)}" title="${t.spk} ${abs(t.s)}–${abs(t.e)}" style="left:${100*t.s/D.len}%;width:${100*(t.e-t.s)/D.len}%"></i>`).join('')+'</div>';}
function liveAt(t){if(!D.live)return '';const k=t-D.live.latency;if(k<0)return '<span class="mute">Live: waiting for the first second of audio…</span>';
  const on=D.live.turns.filter(x=>x.s<=k&&x.e>k).map(x=>x.spk);
  return 'Live readout ('+D.live.latency+' s behind): '+(on.length?[...new Set(on)].map(sp=>`<b class="${spkClass(sp)}">${sp}</b>`).join(on.length>1?' + ':'')+(on.length>1?' <span class="mute">talking at once</span>':' is talking'):'<span class="mute">nobody is talking</span>');}
const nt=Math.round(D.len/30);$('ticks').innerHTML=Array.from({length:nt+1},(_,k)=>`<span>${abs(k*D.len/nt)}</span>`).join('');

// cards
const pct=v=>v==null?'—':Math.round(v*100)+'%';
function card(x,i){
  const role={accepted:'Transcript in the dataset',review:'Proposed transcript, waiting for a person',filler:'Filler transcript, kept in fillers/',rejected:'Best machine guess, not kept'}[x.status];
  const by=x.hverdict==='minor'?'corrected by <b>a person</b> (first written by '+esc(x.src)+')':x.human&&x.status==='accepted'?'written by <b>'+esc(x.src)+'</b>, approved by <b>a person</b>':'written by <b>'+esc(x.src)+'</b>';
  const txt=x.text?`<div class="txt" dir="auto" ${x.status==='rejected'?'style="opacity:.6;text-decoration:line-through"':''}>${esc(x.text)}</div><div class="by">${role}, ${by}</div>`
    :`<div class="txt none">${x.witness.length?'No transcript kept':'Not transcribed'}</div>`;
  const wit=x.witness.length?`<details><summary>What the other ${x.witness.length} models heard (sound-level match with the official text)</summary><div class="wit">`+
    x.witness.map(w=>`<span class="m">${esc(w.model)}</span><span class="p ${w.match==null?'':w.match>=.75?'ok':'no'}">${w.match==null?'—':(w.match>=.75?'✓ ':'✗ ')+pct(w.match)}</span><span dir="auto">${esc(w.text)||'<i>(nothing)</i>'}</span>`).join('')+`</div></details>`:'';
  const meter=x.score!=null&&x.text?`<div class="meter">Confidence <span class="bar"><span class="dot" style="left:${100*x.score}%"></span></span> <b style="color:var(--ink)">${x.score.toFixed(2)}</b> · reject &lt; 0.40 · accept ≥ 0.75</div>`:'';
  return `<div class="card ${x.status}" data-i="${i}" id="c${i}"><div class="top"><span class="badge ${x.status}">${LBL[x.status]}${x.human?' · by a person':''}</span><span class="mine" id="m${i}"></span><span>${abs(x.s)}–${abs(x.e)} · ${x.dur.toFixed(1)} s</span><span>${x.spk}</span><span>${esc(x.lang)}${x.lang_conf!=null?' ('+pct(x.lang_conf)+' sure)':''}</span></div>
  ${txt}<div class="why ${x.status}"><b>${x.human?'Decided by a person':{accepted:'Why it was accepted',review:'Why a person must check it',filler:'Why it was set aside, not rejected',rejected:'Why it was rejected'}[x.status]}</b><ul>${x.why.map(w=>`<li>${esc(w)}</li>`).join('')}</ul></div>${meter}${wit}${act(x,i)}</div>`;
}
function act(x,i){
  const opts=x.options.length?x.options:[{code:'hi',name:'Hindi',text:''}];
  const extra=['hi','ur','mr','pa','en'].filter(c=>!opts.some(o=>o.code===c)).map(c=>({code:c,name:D.lang_names[c]||c,text:null}));
  const sel=[...opts,...extra].map(o=>`<option value="${o.code}">${esc(o.name)}${o.text?(o.code===x.lang_code?' (as proposed)':' (machine version available)'):''}</option>`).join('');
  const title={review:'Your decision: is this transcript right?',accepted:'Disagree? Correct it',filler:'Not just a filler? Correct it',rejected:'Think it should be kept? Rescue it'}[x.status];
  return `<details class="act" id="a${i}" ${x.status==='review'?'open':''}><summary>${title}</summary>
    <div class="row"><label class="help" style="margin:0">Language</label><select id="l${i}">${sel}</select><span class="edited" id="e${i}"></span></div>
    <textarea id="t${i}" dir="auto" placeholder="Type what you hear">${esc(opts[0].text)}</textarea>
    <div class="row">
      <button class="ap" data-v="approve" data-i="${i}">✓ Approve (as written above)</button>
      <button class="rj" data-v="wrong" data-i="${i}">✗ Transcript is wrong</button>
      <button class="rj" data-v="not_speech" data-i="${i}">Not speech</button>
      <button class="cj" data-v="cant_judge" data-i="${i}">Can't judge</button>
      <button data-v="undo" data-i="${i}">Undo</button>
    </div></details>`;
}
$('cards').innerHTML=D.segments.map(card).join('');
let filt='all';
$('filters').innerHTML=[['all',`All ${D.segments.length}`],['accepted',`Accepted ${cnt('accepted')}`],['review',`Needs a human ${cnt('review')}`],['filler',`Filler / backchannel ${cnt('filler')}`],['rejected',`Rejected ${cnt('rejected')}`]].map(([k,l])=>`<button data-f="${k}" class="${k==='all'?'on':''}">${l}</button>`).join('');
$('filters').onclick=e=>{const f=e.target.dataset.f;if(!f)return;filt=f;[...$('filters').children].forEach(b=>b.classList.toggle('on',b.dataset.f===f));
  D.segments.forEach((x,i)=>{$('c'+i).style.display=f==='all'||x.status===f?'':'none'});};

// human decisions: same format as the review/audit pages -> tools/apply_labels.py
const KEY='explorer:'+D.recording, VNAME={correct:'You approved',minor:'You approved with edits',wrong:'You rejected: wrong',not_speech:'You rejected: not speech',cant_judge:"You can't judge"};
let S={};try{S=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}};
const optText=(x,code)=>(x.options.find(o=>o.code===code)||{}).text;
function showDecision(i){
  const x=D.segments[i], d=S[x.id], card=$('c'+i), m=$('m'+i);
  card.classList.toggle('decided',!!d); document.querySelectorAll(`.seg[data-i="${i}"]`).forEach(n=>n.classList.toggle('decided',!!d));
  m.textContent=d?(VNAME[d.verdict]+(d.verdict==='correct'||d.verdict==='minor'?' → accepted':d.verdict==='cant_judge'?'':' → rejected')):'';
  $('a'+i).querySelectorAll('button[data-v]').forEach(b=>{const v=b.dataset.v;b.classList.toggle('on',!!d&&((v==='approve'&&(d.verdict==='correct'||d.verdict==='minor'))||v===d.verdict))});
  if(d){if(d.lang)$('l'+i).value=d.lang;if(d.corrected!=null)$('t'+i).value=d.corrected;}
  edited(i); progress();
}
function edited(i){const x=D.segments[i],t=$('t'+i).value.trim(),l=$('l'+i).value;
  const changed=x.text&&t!==(x.text||'').trim(), lc=x.lang_code&&l!==x.lang_code;
  $('e'+i).textContent=[lc?'language changed':'',changed?'text edited':''].filter(Boolean).join(' · ');
  const ap=$('a'+i).querySelector('button[data-v="approve"]');
  ap.textContent=changed||lc||!x.text?'✓ Approve with my changes':'✓ Approve (as written above)';}
function progress(){const ids=new Set(D.segments.map(x=>x.id)), done=Object.keys(S).filter(k=>ids.has(k));
  const rev=D.segments.filter(x=>x.status==='review'), revDone=rev.filter(x=>S[x.id]).length;
  $('hprog').textContent=`Your decisions: ${revDone} of ${rev.length} clips that need a human` + (done.length>revDone?` (+${done.length-revDone} other corrections)`:'');}
function decide(i,v){
  const x=D.segments[i], t=$('t'+i).value.trim(), l=$('l'+i).value;
  if(v==='undo'){delete S[x.id];save();$('t'+i).value=optText(x,x.lang_code)??(x.text||'');if(x.lang_code)$('l'+i).value=x.lang_code;showDecision(i);return;}
  const o={t:Date.now(),lang:l};
  if(v==='approve'){
    if(!t){alert('Type the transcript first: there is nothing to approve.');$('t'+i).focus();return;}
    const changed=t!==(x.text||'').trim();
    o.verdict=changed||!x.text?'minor':'correct'; if(changed)o.corrected=t;
    if(!changed&&l===x.lang_code)delete o.lang;
  } else o.verdict=v;
  S[x.id]=o;save();showDecision(i);
}
$('cards').addEventListener('click',e=>{const b=e.target.closest('.act button[data-v]');if(b){e.stopPropagation();decide(+b.dataset.i,b.dataset.v);}},true);
$('cards').addEventListener('change',e=>{const s=e.target.closest('select');if(!s)return;const i=+s.id.slice(1),x=D.segments[i],ta=$('t'+i);
  const was=D.segments[i].options.map(o=>o.text);const alt=optText(x,s.value);
  if(alt&&(!ta.value.trim()||was.includes(ta.value.trim())))ta.value=alt;edited(i);});
$('cards').addEventListener('input',e=>{if(e.target.tagName==='TEXTAREA')edited(+e.target.id.slice(1));});
$('cmd').textContent=`python tools/apply_labels.py ~/Downloads/labels_explorer_${D.recording}.json`;
$('dl').onclick=()=>{const blob=new Blob([JSON.stringify({mode:'explorer',recording:D.recording,exported_at:new Date().toISOString(),labels:S},null,1)],{type:'application/json'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`labels_explorer_${D.recording}.json`;a.click();};
$('reset').onclick=()=>{if(confirm('Forget all your decisions on this page?')){S={};save();D.segments.forEach((x,i)=>{$('t'+i).value=optText(x,x.lang_code)??(x.text||'');showDecision(i)});}};
D.segments.forEach((x,i)=>showDecision(i));

// playback
let stopAt=null,cur=-1;
function mark(t){
  const i=D.segments.findIndex(x=>t>=x.s&&t<x.e);
  if(i===cur)return;
  document.querySelectorAll('.cur').forEach(n=>n.classList.remove('cur'));cur=i;
  if(i<0)return;
  document.querySelectorAll(`[data-i="${i}"]`).forEach(n=>n.classList.add('cur'));
}
function playSeg(i,scroll){const x=D.segments[i];stopAt=x.e;au.currentTime=x.s;au.play();if(scroll)$('c'+i).scrollIntoView({behavior:'smooth',block:'center'});}
$('lanes').onclick=e=>{const i=e.target.dataset.i;if(i!==undefined)playSeg(+i,true);else{const r=$('lanes').getBoundingClientRect();stopAt=null;au.currentTime=D.len*(e.clientX-r.left)/r.width;au.play();}};
$('cards').onclick=e=>{if(e.target.closest('details'))return;const c=e.target.closest('.card');if(c)playSeg(+c.dataset.i,false);};
$('play').onclick=()=>{if(!au.paused){au.pause();return;}stopAt=null;if(au.currentTime>=D.len-0.2)au.currentTime=0;au.play();};
au.onplay=()=>$('play').textContent='❚❚ Pause';au.onpause=()=>$('play').textContent='▶ Play excerpt';
function tick(){const t=au.currentTime;$('head').style.left=(100*t/D.len)+'%';if(D.live){const h=liveAt(t);if(h!==$('liveread')._h){$('liveread').innerHTML=h;$('liveread')._h=h;}}$('time').textContent=`${abs(t)}  (excerpt ${fmt(t)} / ${fmt(D.len)})`;mark(t);
  if(stopAt!==null&&t>=stopAt){au.pause();stopAt=null;}requestAnimationFrame(tick);}
requestAnimationFrame(tick);
</script></body></html>"""

if __name__ == "__main__":
    main()
