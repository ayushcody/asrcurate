"""Stage 2 — acoustic quality per segment.

* DNSMOS P.835 (Microsoft, ITU-T P.835 proxy): SIG (speech), BAK (background), OVRL
* SNR: active speech level of the segment vs. the noise floor of its own recording
* clipping ratio, level

Policy: for an ASR corpus, background noise is not a defect - noisy speech with a correct
transcript is exactly the data that makes a model robust in call-centre conditions. So
only *distorted speech* is vetoed (DNSMOS SIG below a floor, OVRL essentially unusable,
heavy clipping, no level above the noise floor). Everything else gets a quality tier
(clean / moderate / noisy) and goes on; the transcript checks downstream decide whether a
noisy segment's text can be trusted, and DNSMOS/SNR feed the decision score.

DNSMOS is cached per segment (keyed by segment id + ingest fingerprint), so re-running with
new thresholds - or on a corpus that grew - only scores new segments.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np

from ..common import Stage, dbfs, load_audio, log, read_jsonl, write_jsonl
from .segment import frame_db

DNSMOS_LEN = int(9.01 * 16000)
# polynomial calibration from Microsoft's dnsmos_local.py (non-personalized)
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


class Quality(Stage):
    name = "quality"
    config_sections = ("quality",)
    upstream = "segment"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._sess = None

    def session(self):
        import onnxruntime as ort

        if self._sess is None:
            path = self.cfg.root / "data/models/dnsmos_sig_bak_ovr.onnx"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                log.info("downloading DNSMOS model")
                urllib.request.urlretrieve(self.cfg["quality"]["dnsmos_url"], path)
            self._sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return self._sess

    def dnsmos(self, a: np.ndarray) -> tuple[float, float, float]:
        sess = self.session()
        if len(a) == 0:
            return 0.0, 0.0, 0.0
        while len(a) < DNSMOS_LEN:
            a = np.concatenate([a, a])
        hops = int(np.floor(len(a) / 16000) - 9.01) + 1
        scores = []
        for i in range(max(1, hops)):
            seg = a[i * 16000: i * 16000 + DNSMOS_LEN]
            if len(seg) < DNSMOS_LEN:
                continue
            sig, bak, ovr = sess.run(None, {"input_1": seg[None, :].astype(np.float32)})[0][0]
            scores.append((P_SIG(sig), P_BAK(bak), P_OVR(ovr)))
        s = np.mean(scores, axis=0)
        return float(s[0]), float(s[1]), float(s[2])

    def run(self, rows):
        q = self.cfg["quality"]
        work = self.cfg.p("work_dir")
        cache_path = work / "quality" / "dnsmos_cache.jsonl"
        im = json.loads((work / "ingest" / "_meta.json").read_text())
        ingest_fp = f"{im['config_hash']}:{im['input_hash']}"   # same ingest => same 16 kHz audio
        key = lambda r: f"{r['segment_id']}|{ingest_fp}"  # noqa: E731
        cache = {c["key"]: c for c in read_jsonl(cache_path)} if cache_path.exists() else {}
        hits = new = 0
        for r in rows:
            if r["hard_fail"]:
                continue
            a = load_audio(work / r["audio_path"], start=r["start"], end=r["end"])
            c = cache.get(key(r))
            if c is None:
                sig, bak, ovr = self.dnsmos(a)
                cache[key(r)] = {"key": key(r), "sig": sig, "bak": bak, "ovr": ovr}
                new += 1
                if new % 200 == 0:  # checkpoint: a crash mid-stage must not lose the scored segments
                    write_jsonl(cache_path, list(cache.values()))
            else:
                sig, bak, ovr, hits = c["sig"], c["bak"], c["ovr"], hits + 1
            e = frame_db(a)
            active = float(10 * np.log10(np.mean(10 ** (np.sort(e)[len(e) // 2:] / 10)))) if len(e) else -100.0
            snr = float(np.clip(active - r["noise_dbfs"], -10, 60))
            clip = float(np.mean(np.abs(a) >= 0.99)) if len(a) else 0.0
            tier = "clean" if ovr >= q["tiers"]["clean"] else "moderate" if ovr >= q["tiers"]["moderate"] else "noisy"
            r.update({"dnsmos_sig": round(sig, 3), "dnsmos_bak": round(bak, 3), "dnsmos_ovrl": round(ovr, 3),
                      "snr_db": round(snr, 2), "clip_ratio": round(clip, 5), "rms_dbfs": round(dbfs(a), 2),
                      "quality_tier": tier})
            if sig < q["min_dnsmos_sig"] or ovr < q["min_dnsmos_ovrl"]:
                r["hard_fail"], r["fail_stage"] = "distorted_speech", self.name
            elif snr < q["min_snr_db"]:
                r["hard_fail"], r["fail_stage"] = "low_snr", self.name
            elif clip > q["max_clip_ratio"]:
                r["hard_fail"], r["fail_stage"] = "clipping", self.name
        write_jsonl(cache_path, list(cache.values()))
        log.info("quality: DNSMOS cache hits %d / %d", hits, sum(1 for r in rows if r.get("dnsmos_ovrl") is not None))
        return rows

