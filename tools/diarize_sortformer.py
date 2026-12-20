"""Run NVIDIA Streaming Sortformer on every mono conversation (in its own NeMo environment).

    uv venv .venv-nemo && VIRTUAL_ENV=.venv-nemo uv pip install "nemo_toolkit[asr]" "torch~=2.14.0"
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-nemo/bin/python tools/diarize_sortformer.py --device mps

Writes data/work/diar/sortformer_<latency>/<source_id>.rttm for each latency:
  30s  offline quality (chunk 340 + right context 40 frames): the speaker check in `validate`;
  1s   streaming, ~1.04 s behind live: what a real-time system would show (clip explorer lane).
NeMo 3.0 needs torch with torch.jit.script (<= 2.14), so it cannot share the main environment.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "work"
SETTINGS = {"1s": (6, 7, 188, 144, 188), "30s": (340, 40, 40, 300, 188)}  # model card, 80 ms frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/diar_streaming_sortformer_4spk-v2.1")
    ap.add_argument("--latency", nargs="+", default=["30s", "1s"], choices=list(SETTINGS))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from nemo.collections.asr.models import SortformerEncLabelModel
    m = SortformerEncLabelModel.from_pretrained(a.model, map_location="cpu").eval().to(a.device)
    sources = [json.loads(l) for l in open(WORK / "ingest" / "manifest.jsonl")]
    mono = [s for s in sources if s["kind"] == "conversation" and not s.get("split_stereo")]
    tmp = WORK / "diar" / "_wav"
    tmp.mkdir(parents=True, exist_ok=True)
    for lat in a.latency:
        sm = m.sortformer_modules
        sm.chunk_len, sm.chunk_right_context, sm.fifo_len, sm.spkcache_update_period, sm.spkcache_len = SETTINGS[lat]
        sm._check_streaming_parameters()
        out = WORK / "diar" / f"sortformer_{lat}"
        out.mkdir(parents=True, exist_ok=True)
        meta = {"model": a.model, "latency": lat, "settings": SETTINGS[lat], "device": a.device, "rtf": {}}
        for s in mono:
            wav = tmp / f"{s['source_id']}.wav"
            if not wav.exists():
                x, sr = sf.read(WORK / s["audio_path"], dtype="float32")
                sf.write(wav, x, sr, subtype="PCM_16")
            t0 = time.time()
            with torch.no_grad():
                segs = m.diarize(audio=[str(wav)], batch_size=1)[0]
            secs = time.time() - t0
            lines = []
            for seg in segs:
                st, en, lab = (seg.split() if isinstance(seg, str) else seg)[:3]
                lines.append(f"SPEAKER {s['source_id']} 1 {float(st):.3f} {float(en) - float(st):.3f} <NA> <NA> {lab} <NA> <NA>\n")
            (out / f"{s['source_id']}.rttm").write_text("".join(lines))
            meta["rtf"][s["source_id"]] = round(secs / s["duration"], 4)
            print(f"{lat} {s['source_id']} {len(lines)} turns, RTF {secs / s['duration']:.3f}", flush=True)
        (out / "_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
