"""Stage 0 — ingest.

Decode every input file, record what it originally was, resample to 16 kHz mono
FLAC, and split stereo call recordings into one source per channel when the
channels carry different speakers. Nothing about the original is lost: the
original sample rate, channel count and bit depth stay in the manifest.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from ..common import Stage, dbfs, file_sha1, log, write_flac

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma"}


class Ingest(Stage):
    name = "ingest"
    config_sections = ("ingest",)

    def files(self) -> list[Path]:
        root = self.cfg.p("input_dir")
        return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT)

    def extra_input_hash(self) -> str:
        blob = "|".join(f"{p.relative_to(self.cfg.p('input_dir'))}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in self.files())
        return hashlib.sha1(blob.encode()).hexdigest()[:12]

    def run(self, _rows):
        c = self.cfg["ingest"]
        sr_out = c["target_sr"]
        out = []
        rejected = []
        audio_dir = self.dir / "audio"
        files = self.files()
        stems = [p.stem for p in files]
        for path in files:
            try:
                data, sr, subtype = _read_checked(path)  # (n, ch) float32, finite, non-empty
            except Exception as e:  # one bad file must not stop a multi-thousand-hour run
                log.warning("ingest: SKIP %s (%s: %s)", path, type(e).__name__, str(e)[:160])
                rejected.append({"source_file": str(path.relative_to(self.cfg.p("input_dir"))),
                                 "reason": f"unreadable:{type(e).__name__}", "detail": str(e)[:300]})
                continue
            # stems are not unique across sub-folders / extensions: disambiguate by path hash
            stem = path.stem if stems.count(path.stem) == 1 else \
                f"{path.stem}.{hashlib.sha1(str(path.relative_to(self.cfg.p('input_dir'))).encode()).hexdigest()[:6]}"
            base = {
                "source_file": str(path.relative_to(self.cfg.p("input_dir"))),
                "source_sha1": file_sha1(path),
                "orig_sr": sr,
                "orig_channels": data.shape[1],
                "orig_subtype": subtype,
                "orig_duration": round(len(data) / sr, 3),
                "orig_clip_ratio": float(np.mean(np.abs(data) >= 0.999)),
            }
            kind = "conversation" if base["orig_duration"] >= c["conversation_min_sec"] else "clip"

            channels: list[tuple[int | None, np.ndarray]]
            corr = None
            if data.shape[1] == 2:
                corr = _corr(data[:, 0], data[:, 1])
                lv = [dbfs(data[:, i]) for i in (0, 1)]
                independent = abs(corr) <= c["stereo"]["split_max_abs_corr"] and min(lv) > c["stereo"]["min_channel_dbfs"]
                if independent:
                    channels = [(0, data[:, 0]), (1, data[:, 1])]
                else:
                    channels = [(None, data.mean(axis=1))]
            else:
                channels = [(None, data[:, 0] if data.ndim == 2 else data)]

            ids = [stem if ch is None else f"{stem}_ch{ch}" for ch, _ in channels]
            for (ch, sig), sid in zip(channels, ids):
                sig = sig - float(np.mean(sig))  # DC offset
                y = soxr.resample(sig, sr, sr_out, quality="VHQ").astype(np.float32) if sr != sr_out else sig.astype(np.float32)
                rel = Path("audio") / f"{sid}.flac"
                write_flac(self.dir / rel, y, sr_out)
                partner = [i for i in ids if i != sid]
                out.append({
                    "source_id": sid,
                    **base,
                    "kind": kind,
                    "channel": ch,
                    "split_stereo": ch is not None,
                    "partner_source_id": partner[0] if partner else None,
                    "stereo_corr": None if corr is None else round(corr, 4),
                    "sr": sr_out,
                    "duration": round(len(y) / sr_out, 3),
                    "rms_dbfs": round(dbfs(y), 2),
                    "peak": round(float(np.max(np.abs(y))) if len(y) else 0.0, 4),
                    "audio_path": str(Path(self.name) / rel),
                })
            log.info("ingest %s: %s, %d ch @ %d Hz, %.1fs -> %s", path.name, kind, data.shape[1], sr,
                     base["orig_duration"], ",".join(ids))
        from ..common import write_jsonl
        write_jsonl(self.dir / "rejected.jsonl", rejected)
        if rejected:
            log.warning("ingest: %d file(s) rejected, see %s", len(rejected), self.dir / "rejected.jsonl")
        return out


def _read_checked(path: Path) -> tuple[np.ndarray, int, str]:
    try:
        subtype = sf.info(str(path)).subtype
    except Exception:
        subtype = "ffmpeg"
    data, sr = _read_any(path)
    if data.size == 0:
        raise ValueError("no audio samples")
    if not np.isfinite(data).all():
        raise ValueError("non-finite (NaN/inf) samples")
    return data, sr, subtype


def _read_any(path: Path) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return data, sr
    except (RuntimeError, sf.LibsndfileError):  # formats libsndfile cannot read: decode through ffmpeg at 48 kHz
        import subprocess
        info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                               "stream=channels", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
        ch = int(info.stdout.strip() or 1)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ar", "48000", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32).reshape(-1, ch).copy(), 48000


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    step = max(1, len(a) // 2_000_000)
    a, b = a[::step].astype(np.float64), b[::step].astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 1.0
