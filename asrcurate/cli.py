"""Command line: `python -m asrcurate run --config configs/default.yaml --stages ingest,segment`."""
from __future__ import annotations

import argparse
import importlib

from .common import load_config, setup_logging

# order matters: each stage reads the manifest of the one before it
STAGES = {
    "ingest": "asrcurate.stages.ingest:Ingest",
    "segment": "asrcurate.stages.segment:Segment",
    "quality": "asrcurate.stages.quality:Quality",
    "lid": "asrcurate.stages.lid:LanguageID",
    "asr": "asrcurate.stages.asr:Transcribe",
    "validate": "asrcurate.stages.validate:Validate",
    "decide": "asrcurate.stages.decide:Decide",
    "fillers": "asrcurate.stages.fillers:Fillers",
    "export": "asrcurate.stages.export:Export",
}


def load_stage(name: str):
    mod, cls = STAGES[name].split(":")
    return getattr(importlib.import_module(mod), cls)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="asrcurate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run pipeline stages")
    r.add_argument("--config", default="configs/default.yaml")
    r.add_argument("--stages", default=",".join(STAGES), help="comma list or a:b range, e.g. ingest:quality")
    r.add_argument("--force", action="store_true", help="ignore stage caches")
    r.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. asr.batch_size=8")
    r.add_argument("--log", default="INFO")
    args = ap.parse_args(argv)
    setup_logging(args.log)
    cfg = load_config(args.config, args.set)
    names = list(STAGES)
    if ":" in args.stages:
        a, b = args.stages.split(":")
        sel = names[names.index(a or names[0]): names.index(b or names[-1]) + 1]
    else:
        sel = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in sel:
        load_stage(s)(cfg).execute(force=args.force)


if __name__ == "__main__":
    main()
