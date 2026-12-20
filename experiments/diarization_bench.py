"""How well does each diarizer separate speakers on *these* phone calls?

There is no human diarization of this data, but the 5 stereo calls carry their own ground truth:
each speaker is on their own channel. Each call is mixed down to mono, exactly like the 14 mono
calls, every diarizer runs on the mix, and its "who spoke when" is scored against the channels
(speech per channel = Silero VAD with the partner's bleed removed, as the segment stage does).

Two versions of the test:
  natural  the calls as recorded. Easy: two of the five have almost no back-and-forth.
  fast     a stress test built from the same voices: each speaker's real speech cut into 1.5-6 s
           turns and interleaved A, B, A, B with gaps of -0.3 to +0.4 s (about 1 change in 7
           overlaps), about 20 speaker changes a minute: busier than the busiest mono call.

Scores, on 10 ms frames with the best one-to-one speaker mapping:
  DER        = (missed speech + false alarm + speaker confusion) / reference speech, no collar
  confusion  = speech given to the wrong speaker: the part that measures speaker separation
  DER@0.25   = the same with a 0.25 s collar around reference boundaries (CALLHOME convention)

    python experiments/diarization_bench.py prepare
    python experiments/diarization_bench.py run --systems ecapa "ecapa[hop=0.25]" pyannote
    .venv-nemo/bin/python experiments/diarization_sortformer.py --latency 1s     # NeMo, own env
    python experiments/diarization_bench.py score
Audio goes to data/work/diar_bench/, hypotheses to experiments/diarization/hyp/<system>/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FR = 0.01
OUT = ROOT / "experiments" / "diarization"
AUDIO = ROOT / "data" / "work" / "diar_bench"
VARIANTS = ("natural", "fast")


# ---------------------------------------------------------------- RTTM
def write_rttm(path, name, turns):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"SPEAKER {name} 1 {s:.3f} {e - s:.3f} <NA> <NA> {l} <NA> <NA>\n"
                            for s, e, l in sorted(turns) if e > s))


def read_rttm(path):
    out = []
    for x in path.read_text().splitlines():
        f = x.split()
        out.append((float(f[3]), float(f[3]) + float(f[4]), f[7]))
    return out


# ---------------------------------------------------------------- scoring
def frames(turns, n):
    labs = sorted({t[2] for t in turns}) or ["none"]
    m = np.zeros((len(labs), n), bool)
    for s, e, l in turns:
        m[labs.index(l), int(round(s / FR)):int(round(e / FR))] = True
    return m, labs


def der(ref, hyp, dur, collar=0.0):
    from scipy.optimize import linear_sum_assignment
    n = int(dur / FR) + 2
    R, _ = frames(ref, n)
    H, hl = frames(hyp, n)
    keep = np.ones(n, bool)
    if collar:
        for s, e, _ in ref:
            for b in (s, e):
                keep[max(0, int((b - collar) / FR)):int((b + collar) / FR)] = False
    R, H = R[:, keep], H[:, keep]
    nr, nh = R.sum(0), H.sum(0)
    total = max(1, nr.sum())
    miss = np.maximum(nr - nh, 0).sum()
    fa = np.maximum(nh - nr, 0).sum()
    cost = -(R.astype(np.int64) @ H.T.astype(np.int64))
    ri, hi = linear_sum_assignment(cost)
    conf = np.minimum(nr, nh).sum() + cost[ri, hi].sum()
    return {"der": (miss + fa + conf) / total, "miss": miss / total, "fa": fa / total, "confusion": conf / total,
            "hyp_speakers": len([l for l in hl if l != "none"]), "ref_min": total * FR / 60}


# ---------------------------------------------------------------- prepare
def prepare():
    import soundfile as sf
    from asrcurate.common import load_audio, load_config
    from asrcurate.stages.segment import Segment, drop_crosstalk, frame_db
    cfg = load_config(str(ROOT / "configs/default.yaml"))
    seg, work = Segment(cfg), cfg.p("work_dir")
    pairs = {}
    for s in (json.loads(l) for l in open(work / "ingest" / "manifest.jsonl")):
        if s.get("split_stereo"):
            pairs.setdefault(s["source_id"].split("_ch")[0], {})[s["channel"]] = s
    AUDIO.mkdir(parents=True, exist_ok=True)
    info = {}
    for rec, chs in sorted(pairs.items()):
        a0, a1 = load_audio(work / chs[0]["audio_path"]), load_audio(work / chs[1]["audio_path"])
        n = min(len(a0), len(a1))
        a0, a1 = a0[:n], a1[:n]
        ref = []
        for ch, (own, other) in enumerate(((a0, a1), (a1, a0))):
            kept, _ = drop_crosstalk(seg.vad(own), frame_db(own), frame_db(other), cfg["segmentation"]["bleed_db"])
            ref += [(s, e, f"ch{ch}") for s, e in kept]
        mix = (a0 + a1) / 2
        mix = (mix / (np.abs(mix).max() + 1e-9) * 0.9).astype(np.float32)
        # fast: interleave the two speakers' own speech in short turns, with some overlap
        rng = np.random.default_rng(7)
        chans = (a0, a1)
        pieces = {0: [], 1: []}
        for s0, e0, l in sorted(ref):
            c = int(l[2])
            t = s0
            while e0 - t >= 0.6:
                L = min(e0 - t, rng.uniform(1.5, 6.0))
                if e0 - (t + L) < 0.6:
                    L = e0 - t
                pieces[c].append((t, t + L))
                t += L
        k = min(len(pieces[0]), len(pieces[1]))
        order = [pieces[i % 2][i // 2] for i in range(2 * k)]
        total = sum(e0 - s0 for s0, e0 in order) + 0.4 * len(order) + 1
        dense = np.zeros(int(total * 16000), np.float32)
        ref_dense, pos = [], 0.2
        for i, (s0, e0) in enumerate(order):
            c = i % 2
            seg_a = chans[c][int(s0 * 16000):int(e0 * 16000)]
            st = int(pos * 16000)
            dense[st:st + len(seg_a)] += seg_a
            ref_dense.append((pos, pos + len(seg_a) / 16000, f"ch{c}"))
            pos = pos + len(seg_a) / 16000 + float(rng.uniform(-0.3, 0.4))
            pos = max(pos, ref_dense[-1][0] + 0.5)
        dense = dense[:int((pos + 0.5) * 16000)]
        dense = (dense / (np.abs(dense).max() + 1e-9) * 0.9).astype(np.float32)
        for v, audio, r in (("natural", mix, ref), ("fast", dense, ref_dense)):
            sf.write(AUDIO / f"{rec}.{v}.wav", audio, 16000, subtype="PCM_16")
            write_rttm(OUT / "ref" / f"{rec}.{v}.rttm", rec, r)
            srt = sorted(r)
            info[f"{rec}.{v}"] = {"minutes": round(len(audio) / 16000 / 60, 2),
                                  "changes": sum(1 for x, y in zip(srt, srt[1:]) if x[2] != y[2]),
                                  "overlap_share": round(float((frames(r, int(len(audio) / 16000 / FR) + 2)[0].sum(0) == 2).sum()
                                                               / max(1, frames(r, int(len(audio) / 16000 / FR) + 2)[0].any(0).sum())), 4)}
        print(rec, info[f"{rec}.natural"], info[f"{rec}.fast"], flush=True)
    (OUT / "ref" / "info.json").write_text(json.dumps(info, indent=1))


# ---------------------------------------------------------------- systems (main env)
def parse(spec):
    m = re.fullmatch(r"(\w+)(?:\[(.*)\])?", spec)
    kw = {}
    for kv in filter(None, (m.group(2) or "").split(",")):
        k, v = kv.split("=")
        kw[k.strip()] = float(v) if re.fullmatch(r"[-\d.]+", v) else v
    return m.group(1), kw


def run(systems):
    import soundfile as sf
    from asrcurate.common import load_config
    from asrcurate.stages.segment import Segment
    cfg = load_config(str(ROOT / "configs/default.yaml"))
    seg = Segment(cfg)
    timing = json.loads((OUT / "timing.json").read_text()) if (OUT / "timing.json").exists() else {}
    for spec in systems:
        name, kw = parse(spec)
        for wav in sorted(AUDIO.glob("*.wav")):
            a, _ = sf.read(wav, dtype="float32")
            t0 = time.time()
            if name == "ecapa":
                d = {**cfg["diarization"], **{f"ecapa_{k}": v for k, v in kw.items() if k in ("window_sec", "hop_sec", "cluster_threshold")}}
                turns = seg._ecapa_diar(a, d)[0]
                if kw:
                    turns = refine(seg, a, turns, kw)
            elif name == "pyannote":
                import torch
                torch.backends.mkldnn.enabled = False   # oneDNN's CPU LSTM fails on Apple silicon
                turns = seg._pyannote(a, cfg["diarization"])[0]
            else:
                raise SystemExit(f"unknown system {name}")
            secs = time.time() - t0
            write_rttm(OUT / "hyp" / spec / f"{wav.stem}.rttm", wav.stem.split(".")[0], turns)
            timing.setdefault(spec, {})[wav.stem] = round(secs / (len(a) / 16000), 4)
            print(f"{spec:28s} {wav.stem:20s} {secs:6.1f}s", flush=True)
            (OUT / "timing.json").write_text(json.dumps(timing, indent=1))


def refine(seg, a, turns, kw):
    """Iteration hooks on top of the clustering (enabled by keyword):
    two=1     force the two biggest clusters (phone calls), folding the rest in;
    resmooth  re-assign every 10 ms frame by short-window similarity to the cluster centroids,
              then a minimum-duration median filter (frames), to sharpen turn changes."""
    labs = sorted({l for _, _, l in turns})
    if kw.get("two") and len(labs) > 2:
        dur = {l: sum(e - s for s, e, x in turns if x == l) for l in labs}
        top = sorted(labs, key=lambda l: -dur[l])[:2]
        emb = {l: seg.embed([a[int(s * 16000):int(e * 16000)] for s, e, x in turns if x == l and e - s > 0.5][:40])
               for l in labs}
        cen = {l: v.mean(0) for l, v in emb.items() if len(v)}
        cos = lambda x, y: float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))  # noqa: E731
        remap = {l: (l if l in top or l not in cen else max(top, key=lambda t: cos(cen[l], cen[t]))) for l in labs}
        turns = [(s, e, remap[l]) for s, e, l in turns]
        labs = top
    rs = kw.get("resmooth")
    if rs:
        win = float(rs)
        cen = {}
        for l in labs:
            pieces = [a[int(s * 16000):int(e * 16000)] for s, e, x in turns if x == l and e - s >= 1.0][:60]
            if pieces:
                cen[l] = seg.embed(pieces).mean(0)
        if len(cen) >= 2:
            ls = list(cen)
            C = np.stack([cen[l] / np.linalg.norm(cen[l]) for l in ls])
            out = []
            for s, e, _ in merge_speech(turns):
                if e - s < 2 * win:
                    out.append((s, e, None))
                    continue
                cs = np.arange(s, e - win / 2, 0.1)
                W = seg.embed([a[int(c * 16000):int(min(e, c + win) * 16000)] for c in cs])
                W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
                lab = (W @ C.T).argmax(1)
                k = int(kw.get("minfr", 5))
                lab = np.array([np.bincount(lab[max(0, i - k):i + k + 1]).argmax() for i in range(len(lab))])
                t = s
                for i in range(1, len(lab) + 1):
                    if i == len(lab) or lab[i] != lab[i - 1]:
                        end = e if i == len(lab) else cs[i] + win / 2
                        out.append((t, end, ls[lab[i - 1]]))
                        t = end
            # short pieces keep their clustering label
            old = sorted(turns)
            fixed = []
            for s, e, l in out:
                if l is None:
                    fixed += [(max(s, x), min(e, y), z) for x, y, z in old if y > s and x < e]
                else:
                    fixed.append((s, e, l))
            turns = fixed
    return turns


def merge_speech(turns, gap=0.05):
    out = []
    for s, e, _ in sorted(turns):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], e), None)
        else:
            out.append((s, e, None))
    return out


# ---------------------------------------------------------------- fusion
def fuse(who, when, name, reach=1.0, minshare=0.0, strict=False):
    """Hybrid diarization: `who` (a neural diarizer, e.g. Sortformer) decides which speaker talks,
    `when` (our Silero-VAD-based output) decides where speech is. Every speech frame takes the
    speaker(s) `who` marks active there (overlap kept); a frame `who` left silent takes the
    nearest `who` speaker within `reach` seconds, else `when`'s own label mapped onto `who`'s.
    Overlap frames `who` is sure of are kept even outside the VAD.
    minshare: a `who` speaker with less than this share of speech is folded into the others
    (Sortformer sometimes splits one voice into a short-lived extra speaker).
    strict: a VAD frame with no `who` speaker within `reach` is dropped, not labelled."""
    from scipy.optimize import linear_sum_assignment
    info = json.loads((OUT / "ref" / "info.json").read_text())
    for ref in sorted((OUT / "ref").glob("*.rttm")):
        W, V = OUT / "hyp" / who / ref.name, OUT / "hyp" / when / ref.name
        if not (W.exists() and V.exists()):
            continue
        n = int(info[ref.stem]["minutes"] * 60 / FR) + 2
        Wm, wl = frames(read_rttm(W), n)
        if minshare:
            share = Wm.sum(1) / max(1, Wm.any(0).sum())
            small = share < minshare
            if small.any() and (~small).sum() >= 1:
                Wm[small] = False
        Vm, vl = frames(read_rttm(V), n)
        speech = Vm.any(0)
        # map `when` labels onto `who` labels by overlap
        cost = -(Vm.astype(np.int64) @ Wm.T.astype(np.int64))
        vi, wi = linear_sum_assignment(cost)
        vmap = {int(v): int(w) for v, w in zip(vi, wi)}
        # nearest active `who` speaker per frame
        act = Wm.any(0)
        idx = np.where(act)[0]
        out = np.zeros_like(Wm)
        k = int(reach / FR)
        for t in np.where(speech)[0]:
            if act[t]:
                out[:, t] = Wm[:, t]
                continue
            j = np.searchsorted(idx, t)
            cands = [c for c in (j - 1, j) if 0 <= c < len(idx) and abs(idx[c] - t) <= k]
            if cands:
                c = min(cands, key=lambda c: abs(idx[c] - t))
                out[:, t] = Wm[:, idx[c]]
            elif not strict:
                v = int(Vm[:, t].argmax())
                if v in vmap and not Wm[vmap[v]].sum() == 0:
                    out[vmap[v], t] = True
        out |= Wm & (Wm.sum(0) >= 2)
        turns = []
        for si, lab in enumerate(wl):
            row = np.concatenate([[False], out[si], [False]])
            d = np.diff(row.astype(int))
            for s0, e0 in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                turns.append((s0 * FR, e0 * FR, lab))
        write_rttm(OUT / "hyp" / name / ref.name, ref.stem.split(".")[0], turns)
    print("fused", name)


# ---------------------------------------------------------------- score
def score():
    info = json.loads((OUT / "ref" / "info.json").read_text())
    timing = json.loads((OUT / "timing.json").read_text()) if (OUT / "timing.json").exists() else {}
    results = {}
    for sysdir in sorted((OUT / "hyp").iterdir()):
        for v in VARIANTS:
            rows = []
            for ref in sorted((OUT / "ref").glob(f"*.{v}.rttm")):
                hp = sysdir / ref.name
                if not hp.exists():
                    break
                R, H = read_rttm(ref), read_rttm(hp)
                dur = info[ref.stem]["minutes"] * 60
                r0, r25 = der(R, H, dur), der(R, H, dur, 0.25)
                rows.append({"rec": ref.stem, **r0, "der_collar": r25["der"], "rtf": timing.get(sysdir.name, {}).get(ref.stem)})
            else:
                if rows:
                    w = np.array([r["ref_min"] for r in rows])
                    avg = {k: float((np.array([r[k] for r in rows]) * w).sum() / w.sum())
                           for k in ("der", "confusion", "miss", "fa", "der_collar")}
                    rt = [r["rtf"] for r in rows if r["rtf"] is not None]
                    avg["rtf"] = float(np.mean(rt)) if rt else None
                    avg["speakers"] = [r["hyp_speakers"] for r in rows]
                    results.setdefault(sysdir.name, {})[v] = {"avg": avg, "per_call": rows}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    md = ["Speaker diarization on the 5 stereo calls mixed to mono, scored against the channels "
          "(10 ms frames, no collar unless stated; lower is better). `fast` interleaves the same voices in 1.5-6 s turns with some overlap. "
          "Real-time factor on an Apple M4 (Sortformer on its GPU, the rest on CPU); hybrids reuse Sortformer's and Silero's outputs.", "",
          "| system | DER natural | confusion natural | DER fast | confusion fast | DER@0.25 s fast | speakers found (true 2) | real-time factor |",
          "|---|---:|---:|---:|---:|---:|---|---:|"]
    for k, r in sorted(results.items(), key=lambda kv: kv[1].get("fast", kv[1].get("natural"))["avg"]["der"]):
        n, d = r.get("natural", {}).get("avg"), r.get("fast", {}).get("avg")
        f = lambda x, key: f"{x[key]:.1%}" if x else "—"  # noqa: E731
        md.append(f"| {k} | {f(n, 'der')} | {f(n, 'confusion')} | {f(d, 'der')} | {f(d, 'confusion')} | {f(d, 'der_collar')} | "
                  f"{','.join(map(str, (d or n)['speakers']))} | {'—' if (d or n)['rtf'] is None else format((d or n)['rtf'], '.3f')} |")
    (OUT / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "score", "fuse"])
    ap.add_argument("--systems", nargs="+", default=["ecapa"])
    ap.add_argument("--who", default="sortformer_1s")
    ap.add_argument("--when", default="ecapa[window_sec=1.0,hop_sec=0.25,two=1]")
    ap.add_argument("--name", default=None)
    ap.add_argument("--reach", type=float, default=1.0)
    ap.add_argument("--minshare", type=float, default=0.0)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    {"prepare": prepare, "run": lambda: run(a.systems), "score": score,
     "fuse": lambda: fuse(a.who, a.when, a.name or f"hybrid[{a.who}+vad]", a.reach, a.minshare, a.strict)}[a.cmd]()
