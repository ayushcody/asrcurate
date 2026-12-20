"""Shared plumbing: config, manifests, audio I/O, stage caching, device choice.

Every stage reads one JSONL manifest and writes another. A stage directory holds
`manifest.jsonl` and `_meta.json`; the meta records the hash of the stage's own
config section plus the hash of its input manifest, so a stage is skipped when
neither changed (resumable, reproducible) and re-run when either did.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf
import yaml

log = logging.getLogger("asrcurate")

PIPELINE_VERSION = "1.0.0"


# --------------------------------------------------------------------------- config
@dataclass
class Config:
    raw: dict
    path: Path

    def __getitem__(self, k):
        return self.raw[k]

    def get(self, k, default=None):
        return self.raw.get(k, default)

    @property
    def root(self) -> Path:
        return self.path.parent.parent if self.path.parent.name == "configs" else self.path.parent

    def p(self, key: str) -> Path:
        """Resolve a path from the `run` section relative to the project root."""
        v = Path(self.raw["run"][key])
        return v if v.is_absolute() else (self.root / v)

    def section_hash(self, *names: str) -> str:
        blob = json.dumps({n: self.raw.get(n) for n in names}, sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    for ov in overrides or []:  # dotted overrides: asr.whisper.model=large-v3
        key, val = ov.split("=", 1)
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(val)
    return Config(raw, path)


# --------------------------------------------------------------------------- device
def pick_device(pref: str = "auto") -> str:
    import torch

    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------- manifests
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")
            n += 1
    tmp.replace(path)  # atomic: a crashed stage never leaves a half manifest
    return n


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def file_sha1(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


class Stage:
    """Base class: subclasses implement `run(rows) -> rows`."""

    name: str = "stage"
    config_sections: tuple[str, ...] = ()
    upstream: str | None = None  # name of the stage whose manifest we read

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dir = cfg.p("work_dir") / self.name
        self.manifest = self.dir / "manifest.jsonl"
        self.meta_path = self.dir / "_meta.json"

    # ---- caching
    def input_path(self) -> Path | None:
        return None if self.upstream is None else self.cfg.p("work_dir") / self.upstream / "manifest.jsonl"

    code_deps: tuple[str, ...] = ()  # extra modules (dotted, under asrcurate) whose code shapes the output

    def code_hash(self) -> str:
        """Hash of the stage's own source (+ code_deps): editing a stage invalidates its cache."""
        import inspect

        h = hashlib.sha1(Path(inspect.getfile(type(self))).read_bytes())  # whole module, helpers included
        for dep in self.code_deps:
            h.update(Path(importlib.import_module(f"asrcurate.{dep}").__file__).read_bytes())
        return h.hexdigest()[:12]

    def fingerprint(self) -> dict:
        inp = self.input_path()
        return {
            "pipeline_version": PIPELINE_VERSION,
            "config_hash": self.cfg.section_hash(*self.config_sections),
            "input_hash": file_sha1(inp)[:12] if inp and inp.exists() else self.extra_input_hash(),
            "code_hash": self.code_hash(),
        }

    def extra_input_hash(self) -> str:
        return "-"

    def is_fresh(self) -> bool:
        if not (self.manifest.exists() and self.meta_path.exists()):
            return False
        meta = json.loads(self.meta_path.read_text())
        return all(meta.get(k) == v for k, v in self.fingerprint().items())

    def execute(self, force: bool = False) -> list[dict]:
        if not force and self.is_fresh():
            log.info("[%s] up to date, skipping", self.name)
            return read_jsonl(self.manifest)
        inp = self.input_path()
        rows = read_jsonl(inp) if inp else []
        t0 = time.time()
        log.info("[%s] running on %d rows", self.name, len(rows))
        out = self.run(rows)
        n = write_jsonl(self.manifest, out)
        meta = {**self.fingerprint(), "rows": n, "seconds": round(time.time() - t0, 1),
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **self.extra_meta()}
        self.meta_path.write_text(json.dumps(meta, indent=2))
        log.info("[%s] wrote %d rows in %.1fs", self.name, n, meta["seconds"])
        return out

    def extra_meta(self) -> dict:
        return {}

    def run(self, rows: list[dict]) -> list[dict]:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- audio
def load_audio(path: str | Path, sr: int = 16000, start: float | None = None,
               end: float | None = None) -> np.ndarray:
    """Load mono float32 audio at `sr`. Files written by ingest are already 16 kHz mono."""
    info = sf.info(str(path))
    if info.samplerate == sr and info.channels == 1:
        s = 0 if start is None else int(round(start * sr))
        e = -1 if end is None else int(round(end * sr))
        a, _ = sf.read(str(path), start=s, stop=None if e == -1 else e, dtype="float32")
        return a
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-to", f"{end:.3f}"]
    cmd += ["-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).copy()


def write_flac(path: Path, audio: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16", format="FLAC")


def dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * np.log10(max(rms, 1e-10))


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
