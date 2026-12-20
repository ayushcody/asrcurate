"""A second, independent opinion on *who* is speaking, for segments cut from mono calls.

The segment stage separates speakers with VAD + ECAPA clustering, which assigns one speaker
per window and so cannot see overlapping speech, and blurs fast turn changes. NVIDIA's
Streaming Sortformer (run by tools/diarize_sortformer.py in its own NeMo environment) predicts
every speaker's activity frame by frame, overlap included. On this corpus's own ground truth
(the 5 stereo calls mixed to mono, experiments/diarization) it gives 4-12x less speech to the
wrong speaker than ECAPA. Here it checks every mono segment:

  speaker_other_share    share of the segment's voiced frames where Sortformer hears only a
                         speaker other than the segment's dominant one: the segment spans a
                         turn change, so its single transcript mixes two people;
  speaker_overlap_share  share of the segment where Sortformer hears two speakers at once;
  sortformer_speaker     the segment's dominant Sortformer speaker, and sortformer_agrees:
                         whether that matches the ECAPA speaker (mapped recording-wide).

Speakers Sortformer keeps for under `min_share` of a recording are folded away first (it
sometimes splits one voice into a short-lived extra speaker; folding them fixed the speaker
count on every benchmark call).
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FR = 0.01


def read_rttm(path: Path):
    out = []
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) >= 8:
            out.append((float(f[3]), float(f[3]) + float(f[4]), f[7]))
    return out


def activity(turns, min_share):
    """Frame-level activity matrix (speakers x 10 ms frames) after folding tiny speakers."""
    labs = sorted({l for _, _, l in turns})
    n = int(max((e for _, e, _ in turns), default=0) / FR) + 2
    m = np.zeros((len(labs), n), bool)
    for s, e, l in turns:
        m[labs.index(l), int(s / FR):int(e / FR)] = True
    if len(labs) > 1 and min_share:
        share = m.sum(1) / max(1, m.any(0).sum())
        keep = share >= min_share
        if keep.sum() >= 1:
            m, labs = m[keep], [l for l, k in zip(labs, keep) if k]
    return m, labs


def source_hash(folder: Path) -> str:
    h = hashlib.sha1()
    if folder.is_dir():
        for f in sorted(folder.glob("*.rttm")):
            h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:12]


def check(rows, folder: Path, cfg) -> dict:
    """Annotate mono-call segments in place; returns counts for the stage metadata."""
    stats = Counter()
    by_src = defaultdict(list)
    for r in rows:
        if r.get("diarization") not in ("channel", "none(clip)", None) and not r.get("hard_fail"):
            by_src[r["source_id"]].append(r)
    for src, rs in by_src.items():
        p = folder / f"{src}.rttm"
        if not p.exists():
            stats["no_rttm"] += len(rs)
            continue
        m, labs = activity(read_rttm(p), cfg.get("min_share", 0.05))
        if not labs:
            continue
        n = m.shape[1]
        # recording-wide mapping from ECAPA speakers to Sortformer speakers, by frame overlap
        ov = defaultdict(Counter)
        for r in rs:
            a, b = int(r["start"] / FR), min(n, int(r["end"] / FR))
            if b > a:
                for k, lab in enumerate(labs):
                    ov[r["speaker_local"]][lab] += int(m[k, a:b].sum())
        ecapa_to_sf = {spk: c.most_common(1)[0][0] for spk, c in ov.items() if c}
        for r in rs:
            a, b = int(r["start"] / FR), min(n, int(r["end"] / FR))
            if b <= a:
                continue
            seg = m[:, a:b]
            voiced = seg.any(0)
            nv = int(voiced.sum())
            if nv == 0:
                r.update(sortformer_speaker=None, speaker_other_share=None, speaker_overlap_share=0.0)
                stats["silent_to_sortformer"] += 1
                continue
            per = seg.sum(1)
            dom = int(per.argmax())
            only_other = (~seg[dom] & voiced).sum()
            r["sortformer_speaker"] = labs[dom]
            r["speaker_other_share"] = round(float(only_other / nv), 3)
            r["speaker_overlap_share"] = round(float((seg.sum(0) >= 2).sum() / (b - a)), 3)
            r["sortformer_agrees"] = ecapa_to_sf.get(r["speaker_local"]) == labs[dom]
            stats["checked"] += 1
            stats["agrees" if r["sortformer_agrees"] else "disagrees"] += 1
            if r["speaker_other_share"] > cfg["max_other_share"]:
                r["review_reasons"].append("speaker_mixed")
                stats["speaker_mixed"] += 1
            if r["speaker_overlap_share"] > cfg["max_overlap_share"]:
                r["review_reasons"].append("overlap_detected")
                stats["overlap_detected"] += 1
            elif r["speaker_overlap_share"] > cfg.get("flag_overlap_share", 1.0):
                r["flags"] = sorted(set(r.get("flags") or []) | {"overlap"})
                stats["overlap_flagged"] += 1
    return dict(stats)
