"""NVIDIA Streaming Sortformer on the diarization benchmark (runs in its own NeMo environment).

    uv venv .venv-nemo && VIRTUAL_ENV=.venv-nemo uv pip install "nemo_toolkit[asr]"
    .venv-nemo/bin/python experiments/diarization_sortformer.py --latency 1s
    .venv-nemo/bin/python experiments/diarization_sortformer.py --latency 30s

Sortformer is an end-to-end neural diarizer: it predicts, for every 80 ms frame, which of up to
4 speakers is talking (so overlap is native), and an arrival-ordered speaker cache keeps the
labels stable while it streams. `--latency` picks the model card's streaming settings:
1s = chunk 6 frames + right context 7 (~1.04 s behind live), 30s = 340 + 40 (offline quality).
Writes experiments/diarization/hyp/sortformer_<latency>/<rec>.<variant>.rttm and timing.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "diarization"
AUDIO = ROOT / "data" / "work" / "diar_bench"
SETTINGS = {  # model card: chunk_len, right_context, fifo_len, update_period, spkcache_len (80 ms frames)
    "1s": (6, 7, 188, 144, 188),
    "10s": (124, 1, 124, 124, 188),
    "30s": (340, 40, 40, 300, 188),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/diar_streaming_sortformer_4spk-v2.1")
    ap.add_argument("--latency", default="1s", choices=list(SETTINGS))
    ap.add_argument("--name", default=None)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--device", default="cpu", help="cpu or mps (Apple GPU) or cuda")
    a = ap.parse_args()
    from nemo.collections.asr.models import SortformerEncLabelModel
    m = SortformerEncLabelModel.from_pretrained(a.model, map_location="cpu").eval().to(a.device)
    sm = m.sortformer_modules
    sm.chunk_len, sm.chunk_right_context, sm.fifo_len, sm.spkcache_update_period, sm.spkcache_len = SETTINGS[a.latency]
    sm._check_streaming_parameters()
    name = a.name or f"sortformer_{a.latency}"
    tpath = OUT / "timing.json"
    wavs = [AUDIO / f for f in a.files] if a.files else sorted(AUDIO.glob("*.wav"))
    for wav in wavs:
        dur = sf.info(wav).duration
        t0 = time.time()
        with torch.no_grad():
            segs = m.diarize(audio=[str(wav)], batch_size=1)[0]
        secs = time.time() - t0
        turns = []
        for s in segs:
            st, en, lab = (s.split() if isinstance(s, str) else s)[:3]
            turns.append((float(st), float(en), str(lab)))
        out = OUT / "hyp" / name / f"{wav.stem}.rttm"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(f"SPEAKER {wav.stem.split('.')[0]} 1 {s:.3f} {e - s:.3f} <NA> <NA> {l} <NA> <NA>\n"
                               for s, e, l in sorted(turns) if e > s))
        timing = json.loads(tpath.read_text()) if tpath.exists() else {}
        timing.setdefault(name, {})[wav.stem] = round(secs / dur, 4)
        tpath.write_text(json.dumps(timing, indent=1))
        print(f"{name} {wav.stem:20s} {len(turns):4d} turns {secs:6.1f}s (RTF {secs / dur:.3f})", flush=True)


if __name__ == "__main__":
    main()
