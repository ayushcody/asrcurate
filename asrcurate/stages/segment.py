"""Stage 1 — segmentation: VAD + diarization -> single-speaker utterances.

Three input kinds are handled differently:
  * conversation (mono)   : Silero VAD ∩ exclusive diarization turns -> speaker pieces
  * split stereo channel  : one speaker per channel; VAD per channel, then speech that is
                            much quieter than the partner channel is dropped as crosstalk
  * clip (< 60 s)         : already one utterance; trimmed to speech with a fixed pad

Pieces of the same speaker are merged across short pauses up to `max_sec`; anything
longer is split at the deepest pause. Every segment keeps the noise floor of its source
(for SNR), its overlap ratio, and its speech ratio. Rejected segments are kept in the
manifest with `hard_fail` set, so the final report can account for every second.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common import Stage, load_audio, log, pick_device

FRAME = 0.010  # energy frame hop (s)


class Segment(Stage):
    name = "segment"
    config_sections = ("vad", "diarization", "segmentation")
    upstream = "ingest"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.device = pick_device(cfg["run"]["device"])
        self._vad = None
        self._diar = None
        self._ecapa = None
        self.backend_used = None

    def extra_meta(self):
        return {"diarization_backend": self.backend_used, "device": self.device}

    # ------------------------------------------------------------------ main
    def run(self, sources):
        work = self.cfg.p("work_dir")
        by_id = {s["source_id"]: s for s in sources}
        cache: dict[str, dict] = {}

        def analyse(src):
            if src["source_id"] not in cache:
                a = load_audio(work / src["audio_path"])
                speech = self.vad(a)
                cache[src["source_id"]] = {"audio": a, "speech": speech, "energy": frame_db(a),
                                           "noise_dbfs": noise_floor(a, speech)}
            return cache[src["source_id"]]

        rows = []
        for src in sources:
            info = analyse(src)
            a, speech = info["audio"], info["speech"]
            dur = len(a) / 16000
            if src["kind"] == "clip":
                pieces = [(s, e, "spk0") for s, e in speech]
                overlaps: list[tuple[float, float]] = []
                xtalk = None
                diar = "none(clip)"
            elif src.get("split_stereo"):
                partner = analyse(by_id[src["partner_source_id"]])
                pieces, xtalk = drop_crosstalk(speech, info["energy"], partner["energy"],
                                               self.cfg["segmentation"]["bleed_db"])
                pieces = [(s, e, f"ch{src['channel']}") for s, e in pieces]
                overlaps = []
                diar = "channel"
            else:
                turns, overlaps = self.diarize(a)
                pieces = intersect(speech, turns)
                xtalk = None
                diar = self.backend_used
            segs = build_segments(pieces, info["energy"], dur, self.cfg["segmentation"],
                                  clip=src["kind"] == "clip")
            spk_prefix = src["source_id"].split("_ch")[0] if src.get("split_stereo") else src["source_id"]
            for s in segs:
                rows.append(self.make_row(src, s, overlaps, xtalk, info, spk_prefix, diar))
            if not segs:
                rows.append(self.make_row(src, {"start": 0.0, "end": round(dur, 3), "spk": "none",
                                                "fail": "no_speech"}, [], None, info, spk_prefix, diar))
            log.info("segment %s (%s): %d speech regions -> %d segments", src["source_id"], src["kind"],
                     len(speech), len(segs))
            if src["kind"] == "clip" or not src.get("split_stereo"):
                cache.pop(src["source_id"], None)  # stereo partners stay until both are done
        self.link_speakers(rows, work)
        return rows

    def make_row(self, src, s, overlaps, xtalk, info, spk_prefix, diar):
        seg = self.cfg["segmentation"]
        start, end = s["start"], s["end"]
        dur = round(end - start, 3)
        ov = overlap_seconds(start, end, overlaps) / dur if dur > 0 else 0.0
        sp = overlap_seconds(start, end, info["speech"]) / dur if dur > 0 else 0.0
        flags, fail = [], s.get("fail")
        if fail is None:
            if dur < seg["min_sec"]:
                fail = "too_short"
            elif ov > seg["max_overlap_ratio"]:
                fail = "overlapped_speech"
        if dur < seg["short_sec"]:
            flags.append("short")
        if ov > 0:
            flags.append("some_overlap")
        if s.get("split"):
            flags.append("split_at_pause")
        return {
            "segment_id": f"{src['source_id']}__{int(round(start * 1000)):08d}-{int(round(end * 1000)):08d}",
            "source_id": src["source_id"],
            "source_file": src["source_file"],
            "audio_path": src["audio_path"],
            "kind": src["kind"],
            "channel": src.get("channel"),
            "orig_sr": src["orig_sr"],
            "orig_channels": src["orig_channels"],
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": dur,
            "speaker_local": f"{spk_prefix}_{s['spk']}",
            "diarization": diar,
            "speech_ratio": round(sp, 3),
            "overlap_ratio": round(ov, 3),
            "crosstalk_dropped_sec": None if xtalk is None else round(xtalk, 2),
            "noise_dbfs": round(info["noise_dbfs"], 2),
            "flags": flags,
            "hard_fail": fail,
            "fail_stage": "segment" if fail else None,
        }

    # ------------------------------------------------------------------ models
    def vad(self, a: np.ndarray) -> list[tuple[float, float]]:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        if self._vad is None:
            self._vad = load_silero_vad(onnx=True)  # ONNX: same model, no TorchScript dependency
        v = self.cfg["vad"]
        ts = get_speech_timestamps(torch.from_numpy(a), self._vad, threshold=v["threshold"], sampling_rate=16000,
                                   min_speech_duration_ms=v["min_speech_ms"],
                                   min_silence_duration_ms=v["min_silence_ms"],
                                   speech_pad_ms=v["speech_pad_ms"], return_seconds=True)
        return [(float(t["start"]), float(t["end"])) for t in ts]

    def diarize(self, a: np.ndarray):
        d = self.cfg["diarization"]
        if d["backend"] == "pyannote":
            try:
                return self._pyannote(a, d)
            except Exception as e:  # gated model not accepted, no network, ...
                log.warning("pyannote unavailable (%s: %s) -> falling back to ECAPA clustering",
                            type(e).__name__, str(e)[:120])
                d = {**d, "backend": "ecapa"}
        return self._ecapa_diar(a, d)

    def _pyannote(self, a, d):
        import torch
        from pyannote.audio import Pipeline

        if self._diar is None:
            self._diar = Pipeline.from_pretrained(d["pyannote_model"], revision=d.get("pyannote_revision"))
            if self._diar is None:
                raise RuntimeError("pipeline not accessible")
            dev = "cpu" if self.device == "mps" else self.device  # pyannote clustering is unreliable on MPS
            self._diar.to(torch.device(dev))
        out = self._diar({"waveform": torch.from_numpy(a)[None], "sample_rate": 16000})
        ann = getattr(out, "speaker_diarization", out)
        excl = getattr(out, "exclusive_speaker_diarization", None)
        turns_all = [(t.start, t.end, lab) for t, _, lab in ann.itertracks(yield_label=True)]
        src = excl if excl is not None else ann
        turns = [(t.start, t.end, lab) for t, _, lab in src.itertracks(yield_label=True)]
        self.backend_used = "pyannote"
        return turns, overlap_regions(turns_all)

    def _ecapa_diar(self, a, d):
        """Fallback diarizer: ECAPA embeddings on sliding windows + agglomerative clustering."""
        from sklearn.cluster import AgglomerativeClustering

        speech = self.vad(a)
        win, hop = d["ecapa_window_sec"], d["ecapa_hop_sec"]
        wins = []
        for s, e in speech:
            if e - s < 0.5:
                continue
            t = s
            while True:
                we = min(t + win, e)
                wins.append((t, we))
                if we >= e:
                    break
                t += hop
        if len(wins) < 2:
            self.backend_used = "ecapa"
            return [(s, e, "S0") for s, e in speech], []
        emb = self.embed([a[int(s * 16000):int(e * 16000)] for s, e in wins])
        labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                         distance_threshold=d["ecapa_cluster_threshold"]).fit_predict(emb)
        # fold tiny clusters (<5% of windows) into the nearest large one
        counts = np.bincount(labels)
        big = [k for k in range(len(counts)) if counts[k] >= max(3, 0.05 * len(labels))] or [int(np.argmax(counts))]
        cent = {k: emb[labels == k].mean(0) for k in big}
        for i, l in enumerate(labels):
            if l not in cent:
                labels[i] = max(big, key=lambda k: float(np.dot(emb[i], cent[k]) /
                                                        (np.linalg.norm(emb[i]) * np.linalg.norm(cent[k]) + 1e-9)))
        # frame-level assignment: each 10 ms frame takes the label of the window whose centre is nearest
        turns = []
        centres = np.array([(s + e) / 2 for s, e in wins])
        for s, e in speech:
            t = np.arange(s, e, FRAME)
            if len(t) == 0:
                continue
            lab = labels[np.abs(centres[None, :] - t[:, None]).argmin(1)]
            start = t[0]
            for i in range(1, len(t) + 1):
                if i == len(t) or lab[i] != lab[i - 1]:
                    turns.append((float(start), float(min(t[i - 1] + FRAME, e)), f"S{lab[i - 1]}"))
                    if i < len(t):
                        start = t[i]
        self.backend_used = "ecapa"
        return turns, []

    def embed(self, chunks: list[np.ndarray]) -> np.ndarray:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        if self._ecapa is None:
            dev = "cuda" if self.device == "cuda" else "cpu"
            self._ecapa = EncoderClassifier.from_hparams(source=self.cfg["diarization"]["ecapa_model"],
                                                         run_opts={"device": dev})
        out = []
        for i in range(0, len(chunks), 64):
            batch = chunks[i:i + 64]
            n = max(len(c) for c in batch)
            x = torch.zeros(len(batch), n)
            lens = torch.zeros(len(batch))
            for j, c in enumerate(batch):
                x[j, :len(c)] = torch.from_numpy(c)
                lens[j] = len(c) / n
            with torch.no_grad():
                e = self._ecapa.encode_batch(x.to(self._ecapa.device), lens.to(self._ecapa.device))
            out.append(e.squeeze(1).cpu().numpy())
        return np.concatenate(out)

    # ------------------------------------------------------------------ speaker linking
    def link_speakers(self, rows, work):
        """Cluster local speakers across recordings so train/dev/test can be split by voice."""
        from sklearn.cluster import AgglomerativeClustering

        by_spk = defaultdict(list)
        for r in rows:
            if r["hard_fail"] is None:
                by_spk[r["speaker_local"]].append(r)
        names, embs = [], []
        for spk, segs in by_spk.items():
            segs = sorted(segs, key=lambda r: -r["duration"])
            take, total = [], 0.0
            for r in segs:  # up to 30 s of the speaker's longest segments
                take.append(load_audio(work / r["audio_path"], start=r["start"], end=r["end"]))
                total += r["duration"]
                if total >= 30:
                    break
            e = self.embed(take)
            w = np.array([len(t) for t in take], dtype=float)
            v = (e * w[:, None]).sum(0) / w.sum()
            names.append(spk)
            embs.append(v / (np.linalg.norm(v) + 1e-9))
        if len(names) >= 2:
            # conservative threshold: only merge voices that are clearly the same person
            lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                          distance_threshold=0.35).fit_predict(np.stack(embs))
        else:
            lab = np.zeros(len(names), dtype=int)
        gid = {n: f"G{int(l):04d}" for n, l in zip(names, lab)}
        for r in rows:
            r["speaker_global"] = gid.get(r["speaker_local"])
        log.info("speaker linking: %d local speakers -> %d global", len(names), len(set(gid.values())))


# ---------------------------------------------------------------------- pure functions
def frame_db(a: np.ndarray, win: float = 0.025, hop: float = FRAME) -> np.ndarray:
    w, h = int(win * 16000), int(hop * 16000)
    if len(a) < w:
        return np.array([-100.0])
    n = 1 + (len(a) - w) // h
    idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
    p = np.mean(a[idx].astype(np.float64) ** 2, axis=1)
    return 10 * np.log10(np.maximum(p, 1e-12))


def noise_floor(a: np.ndarray, speech: list[tuple[float, float]]) -> float:
    """Median frame level of non-speech frames; falls back to the 10th percentile."""
    e = frame_db(a)
    mask = np.ones(len(e), bool)
    for s, t in speech:
        mask[max(0, int(s / FRAME) - 5): int(t / FRAME) + 5] = False
    return float(np.median(e[mask])) if mask.sum() >= 100 else float(np.percentile(e, 10))


def intersect(speech, turns):
    out = []
    for ts, te, spk in sorted(turns):
        for s, e in speech:
            lo, hi = max(s, ts), min(e, te)
            if hi - lo >= 0.2:
                out.append((lo, hi, spk))
    return sorted(out)


def overlap_regions(turns):
    """Regions where two or more speakers are active, from non-exclusive turns."""
    ev = sorted([(s, 1) for s, _, _ in turns] + [(e, -1) for _, e, _ in turns])
    out, active, start = [], 0, None
    for t, d in ev:
        prev = active
        active += d
        if prev < 2 <= active:
            start = t
        elif prev >= 2 > active and start is not None:
            out.append((start, t))
    return out


def overlap_seconds(s, e, regions):
    return sum(max(0.0, min(e, b) - max(s, a)) for a, b in regions)


def drop_crosstalk(speech, own_db, partner_db, bleed_db):
    """Keep only speech where this channel is not much quieter than its partner."""
    kept, dropped = [], 0.0
    for s, e in speech:
        i, j = int(s / FRAME), max(int(s / FRAME) + 1, int(e / FRAME))
        own = own_db[i:j]
        par = partner_db[i:j] if j <= len(partner_db) else partner_db[i:]
        n = min(len(own), len(par))
        if n == 0:
            continue
        loud = own[:n] >= par[:n] - bleed_db  # frames where this mic is plausibly the talker
        # run-length on the frame mask, keeping runs of >= 0.3 s
        t0 = None
        for k in range(n + 1):
            on = k < n and loud[k]
            if on and t0 is None:
                t0 = k
            elif not on and t0 is not None:
                if (k - t0) * FRAME >= 0.3:
                    kept.append((s + t0 * FRAME, s + k * FRAME))
                else:
                    dropped += (k - t0) * FRAME
                t0 = None
        dropped += (n - loud.sum()) * FRAME
    return kept, dropped


def build_segments(pieces, energy_db, dur, cfg, clip=False):
    """Merge same-speaker pieces over short pauses, split overlong runs, pad edges."""
    if not pieces:
        return []
    if clip:  # a clip is one utterance: speech hull
        segs = [{"start": pieces[0][0], "end": pieces[-1][1], "spk": pieces[0][2]}]
    else:
        segs = []
        cur = None
        for s, e, spk in sorted(pieces):
            if cur and spk == cur["spk"] and s - cur["end"] <= cfg["merge_gap_sec"] and e - cur["start"] <= cfg["max_sec"]:
                cur["end"] = max(cur["end"], e)
                cur["pieces"].append((s, e))
            else:
                if cur:
                    segs.append(cur)
                cur = {"start": s, "end": e, "spk": spk, "pieces": [(s, e)]}
        segs.append(cur)
    out = []
    for sg in segs:
        out.extend(split_long(sg, energy_db, cfg["max_sec"]))
    # pad without crossing into the neighbour's speech
    out.sort(key=lambda x: x["start"])
    for i, sg in enumerate(out):
        left = out[i - 1]["end"] if i > 0 else 0.0
        right = out[i + 1]["start"] if i + 1 < len(out) else dur
        sg["start"] = max(0.0, sg["start"] - min(cfg["pad_sec"], max(0.0, (sg["start"] - left) / 2)))
        sg["end"] = min(dur, sg["end"] + min(cfg["pad_sec"], max(0.0, (right - sg["end"]) / 2)))
        sg["start"], sg["end"] = round(sg["start"], 3), round(sg["end"], 3)
        sg.pop("pieces", None)
    return out


def split_long(sg, energy_db, max_sec):
    if sg["end"] - sg["start"] <= max_sec:
        return [sg]
    s, e = sg["start"], sg["end"]
    # prefer a real pause between merged pieces, else the quietest 100 ms in the middle half
    gaps = [(b[0] - a[1], (a[1] + b[0]) / 2) for a, b in zip(sg.get("pieces", []), sg.get("pieces", [])[1:])
            if s + 0.25 * (e - s) <= (a[1] + b[0]) / 2 <= e - 0.25 * (e - s)]
    if gaps:
        cut = max(gaps)[1]
    else:
        i0, i1 = int((s + 0.25 * (e - s)) / FRAME), int((e - 0.25 * (e - s)) / FRAME)
        seg = energy_db[i0:i1]
        k = int(np.argmin(np.convolve(seg, np.ones(10) / 10, mode="same"))) if len(seg) else (i1 - i0) // 2
        cut = (i0 + k) * FRAME
    left = {"start": s, "end": cut, "spk": sg["spk"], "split": True,
            "pieces": [p for p in sg.get("pieces", []) if p[1] <= cut]}
    right = {"start": cut, "end": e, "spk": sg["spk"], "split": True,
             "pieces": [p for p in sg.get("pieces", []) if p[0] >= cut]}
    return split_long(left, energy_db, max_sec) + split_long(right, energy_db, max_sec)
