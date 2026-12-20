"""Decode one panel model ahead of the ASR stage and fill its hypothesis cache.

Each model can run wherever it is fastest: IndicConformer's RNNT decoder makes many small
ONNX calls and runs faster on a multi-core CPU than on a T4, while Qwen3-ASR needs a GPU.
The ASR stage later finds these hypotheses in work_dir/asr/hyp_cache/<model>.jsonl (keyed
by segment, language and model signature) and decodes only what is missing.

Segments and their resolved languages come from an earlier ASR manifest (language
resolution is deterministic, so the stage resolves to the same labels).

    python tools/prefill_model.py --model indicconformer --from data/work/asr/manifest.jsonl
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asrcurate.common import load_audio, load_config, read_jsonl, setup_logging  # noqa: E402
from asrcurate.stages.asr import Transcribe, panel_for  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", required=True, choices=["whisper", "indicconformer", "qwen", "indictranscribe"])
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--chunk", type=int, default=200, help="segments per cache flush")
    a = ap.parse_args()
    setup_logging("INFO")
    cfg = load_config(a.config, a.set)
    t = Transcribe(cfg)
    rows = [r for r in read_jsonl(Path(a.src)) if not r["hard_fail"] and a.model in panel_for(cfg, r["lang"])]
    work = cfg.p("work_dir")
    audio = {r["segment_id"]: load_audio(work / r["audio_path"], start=r["start"], end=r["end"]) for r in rows}
    for r in rows:
        r["hyps"] = {}
    runner = {"whisper": t.whisper, "indicconformer": t.indicconformer, "qwen": t.qwen,
              "indictranscribe": t.indictranscribe}[a.model]
    t0 = time.time()
    for i in range(0, len(rows), a.chunk):  # the cache is written per chunk: a crash loses one chunk at most
        t.run_cached(a.model, rows[i:i + a.chunk], audio, runner)
    print(f"PREFILL DONE {a.model}: {len(rows)} segments, {sum(r['duration'] for r in rows) / 3600:.2f} h audio, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
