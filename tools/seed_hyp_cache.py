"""Seed the ASR stage's per-model hypothesis cache from an earlier ASR manifest.

Used when a model is added to the panel: the models that did not change (e.g. Whisper,
42 min on a T4 for this corpus) are taken from the previous run instead of re-decoded.
Only hypotheses produced with the same model signature are valid, so the signature is
recomputed from the current config and the device the earlier run used.

    python tools/seed_hyp_cache.py --model whisper --device cuda \
        --from data/work/asr/manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asrcurate.common import load_config, read_jsonl  # noqa: E402
from asrcurate.stages.asr import HypCache, model_signature  # noqa: E402

DROP = {"ctc_score", "ctc_oov"}  # recomputed by the stage's scoring step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", required=True, help="device the earlier run used (cuda or mps)")
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    sig = model_signature(cfg, a.model, a.device)
    cache = HypCache(cfg.p("work_dir") / "asr" / "hyp_cache", a.model, sig)
    rows = []
    for r in read_jsonl(Path(a.src)):
        h = (r.get("hyps") or {}).get(a.model)
        if h is not None and cache.get(r) is None:
            rows.append({"segment_id": r["segment_id"], "lang": r["lang"],
                         "hyps": {a.model: {k: v for k, v in h.items() if k not in DROP}}})
    cache.put(rows, a.model)
    print(json.dumps({"model": a.model, "signature": sig, "seeded": len(rows), "cache": str(cache.path)}))


if __name__ == "__main__":
    main()
