"""Qwen3-ASR on the FLEURS sample (Hindi and English, the only panel languages it supports).

Same model revision, dtype and forced-language decoding as the pipeline's runner
(asrcurate/stages/asr.py: Transcribe.qwen). Kept standalone because the qwen-asr package
pins library versions that the other models should not share: run it from its own
environment, then score with fleurs_benchmark.py.

    python experiments/fleurs_qwen.py --device mps      # writes experiments/fleurs/hyps_qwen.jsonl
    python experiments/fleurs_benchmark.py score
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from qwen_asr import Qwen3ASRModel

ROOT = Path(__file__).resolve().parents[1]
MODEL, REV = "Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5"
NAMES = {"hi": "Hindi", "en": "English"}

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="mps")
ap.add_argument("--batch-size", type=int, default=8)
a = ap.parse_args()

rows = []
for lang in NAMES:
    d = ROOT / "data" / "bench" / "fleurs" / lang
    for name in json.load(open(d / "refs.json", encoding="utf-8")):
        wav, sr = sf.read(d / name, dtype="float32")
        rows.append({"segment_id": f"fleurs_{lang}_{Path(name).stem}", "lang": lang, "wav": wav})

model = Qwen3ASRModel.from_pretrained(snapshot_download(MODEL, revision=REV), dtype=torch.float16,
                                      device_map=a.device, max_inference_batch_size=a.batch_size,
                                      max_new_tokens=448)
t0 = time.time()
out = []
for i in range(0, len(rows), a.batch_size):
    b = rows[i:i + a.batch_size]
    res = model.transcribe(audio=[(r["wav"], 16000) for r in b], language=[NAMES[r["lang"]] for r in b])
    out += [{"segment_id": r["segment_id"], "lang": r["lang"], "text": o.text} for r, o in zip(b, res)]
secs = sum(len(r["wav"]) for r in rows) / 16000
(ROOT / "experiments" / "fleurs").mkdir(parents=True, exist_ok=True)
with open(ROOT / "experiments" / "fleurs" / "hyps_qwen.jsonl", "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
print(f"DECODED qwen: {len(out)} clips, {secs / 60:.1f} min audio in {time.time() - t0:.0f} s on {a.device}")
