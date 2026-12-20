"""Fault-injection tests for asrcurate (CPU only, no models). Not part of the project tree.
Run against the original or patched package:
  pytest tests/test_faults.py   (feeds the pipeline broken inputs: corrupt, empty, NaN, m4a, clashing names)
"""
import os, subprocess, json
from pathlib import Path
import numpy as np, pytest, soundfile as sf
from asrcurate.common import load_config, read_jsonl
from asrcurate.stages.ingest import Ingest

PROJECT = Path(os.environ.get("ASR_PROJECT") or Path(__file__).resolve().parents[1])
SR = 16000
def tone(sec=3.0, f=220.0):
    t = np.arange(int(sec * SR)) / SR
    return (0.2 * np.sin(2 * np.pi * f * t)).astype(np.float32)

def cfg(tmp_path):
    return load_config(PROJECT / "configs/default.yaml",
                       [f"run.input_dir={tmp_path/'in'}", f"run.work_dir={tmp_path/'work'}", f"run.output_dir={tmp_path/'out'}"])

def ingest(tmp_path):
    return Ingest(cfg(tmp_path)).execute()

@pytest.fixture
def inp(tmp_path):
    (tmp_path / "in").mkdir()
    return tmp_path / "in"

def test_corrupt_files_do_not_abort_run(inp, tmp_path):
    sf.write(inp / "good.wav", tone(), SR)
    (inp / "empty.wav").write_bytes(b"")
    (inp / "text.wav").write_text("not audio")
    (inp / "trunc_header.wav").write_bytes((inp / "good.wav").read_bytes()[:30])
    rows = ingest(tmp_path)                       # currently: LibsndfileError, run aborted
    assert [r["source_id"] for r in rows] == ["good"]

def test_m4a_is_decoded_via_ffmpeg(inp, tmp_path):
    sf.write(inp / "ref.wav", tone(), SR)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(inp / "ref.wav"), "-c:a", "aac", str(inp / "clip.m4a")], check=True)
    rows = ingest(tmp_path)                       # currently: sf.info() raises before the ffmpeg fallback
    assert {r["source_id"] for r in rows} == {"ref", "clip"}

def test_same_stem_in_two_folders_keeps_both(inp, tmp_path):
    (inp / "x").mkdir(); (inp / "y").mkdir()
    sf.write(inp / "x/a.wav", tone(f=200), SR)
    sf.write(inp / "y/a.wav", tone(f=400), SR)
    rows = ingest(tmp_path)
    ids = [r["source_id"] for r in rows]
    assert len(set(ids)) == 2                     # currently: both "a"; second FLAC overwrites the first
    flacs = {Path(tmp_path / "work" / r["audio_path"]).read_bytes() for r in rows}
    assert len(flacs) == 2

def test_nan_samples_rejected_not_silently_poisoned(inp, tmp_path):
    a = tone(); a[100:200] = np.nan
    sf.write(inp / "nan.wav", a, SR, subtype="FLOAT")
    sf.write(inp / "good.wav", tone(), SR)
    rows = ingest(tmp_path)                       # currently: row emitted with rms/peak = NaN and an all-NaN signal
    for r in rows:
        assert np.isfinite(r["rms_dbfs"]) and np.isfinite(r["peak"])
    assert [r["source_id"] for r in rows] == ["good"]

def test_zero_frame_wav_rejected(inp, tmp_path):
    sf.write(inp / "zero.wav", np.zeros(0, np.float32), SR)
    sf.write(inp / "good.wav", tone(), SR)
    rows = ingest(tmp_path)                       # currently: unreadable 0-frame FLAC written; segment stage crashes later
    for r in rows:
        assert sf.info(str(tmp_path / "work" / r["audio_path"])).frames > 0

def test_edited_input_same_size_invalidates_cache(inp, tmp_path):
    p = inp / "s.wav"
    a = tone(); sf.write(p, a, SR, subtype="PCM_16")
    st = Ingest(cfg(tmp_path)); st.execute()
    first = (tmp_path / "work/ingest/audio/s.flac").read_bytes()
    sf.write(p, a[::-1].copy() * 0.5, SR, subtype="PCM_16")      # same byte size, different audio
    os.utime(p, (1, 2_000_000_000))
    assert not Ingest(cfg(tmp_path)).is_fresh()   # currently: fresh -> stale audio reused

def test_lid_survives_one_model_failing(monkeypatch, inp, tmp_path):
    from asrcurate.stages.lid import LanguageID
    c = cfg(tmp_path)
    st = LanguageID(c); n = len(st.langs)
    monkeypatch.setattr(LanguageID, "mms", lambda self, *a: (_ for _ in ()).throw(OSError("weights missing")))
    monkeypatch.setattr(LanguageID, "voxlingua", lambda self, name, live, audio: {r["segment_id"]: np.full(n, 1.0 / n) for r in live})
    import asrcurate.stages.lid as lidmod
    monkeypatch.setattr(lidmod, "load_audio", lambda *a, **k: np.zeros(16000, np.float32))
    rows = [{"segment_id": "s1", "audio_path": "x", "start": 0, "end": 1, "duration": 1.0, "hard_fail": None,
             "kind": "clip", "speaker_local": "s", "flags": []}]
    out = st.run(rows)                            # currently: OSError propagates, whole stage dies
    assert out[0]["lang"] in st.langs
