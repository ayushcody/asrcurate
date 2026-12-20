"""Put a person's decisions into the dataset.

    python tools/apply_labels.py ~/Downloads/labels_explorer_audio_033.json [more.json ...]
    python tools/apply_labels.py            # re-apply data/human_labels/ (e.g. after removing a file)

Takes label files downloaded from the review pages (clip explorer, review queue, audit),
stores them in `decide.human_labels_dir` (data/human_labels/), and re-runs decide -> export,
where a person's decision overrides the machine's: approved -> accepted with the person's
text and language, wrong / not speech -> rejected. Export rebuilds data/output from scratch,
so the review pages are kept aside and put back, and clip-explorer pages are rebuilt to
show the new decisions. Prints what moved.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def statuses(path: Path) -> dict:
    if not path.exists():
        return {}
    return {r["segment_id"]: r["status"] for r in map(json.loads, open(path, encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="*", help="label JSON files downloaded from the review pages "
                    "(none: re-apply what is in human_labels_dir, e.g. after deleting a file there)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides passed to the pipeline")
    a = ap.parse_args()

    from asrcurate.common import load_config
    cfg = load_config(ROOT / a.config, a.set)
    dest = ROOT / cfg["decide"]["human_labels_dir"]
    dest.mkdir(parents=True, exist_ok=True)
    n_labels = 0
    for f in map(lambda p: Path(p).expanduser(), a.labels):
        data = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(data.get("labels"), dict):
            sys.exit(f"{f}: not a label file (no 'labels' object)")
        n_labels += sum(1 for v in data["labels"].values() if v.get("verdict") and v["verdict"] != "cant_judge")
        shutil.copy2(f, dest / f.name)
        print(f"stored {f.name}: {len(data['labels'])} decisions -> {dest / f.name}")

    work, out = cfg.p("work_dir"), cfg.p("output_dir")
    final = work / "fillers" / "manifest.jsonl"
    before = statuses(final)
    review_dir = out / "review"
    keep = [p for p in review_dir.glob("*") if p.suffix in (".html", ".json")] if review_dir.exists() else []
    with tempfile.TemporaryDirectory() as tmp:
        for p in keep:
            shutil.copy2(p, Path(tmp) / p.name)
        cmd = [sys.executable, "-m", "asrcurate", "run", "--config", str(ROOT / a.config), "--stages", "decide:export"]
        if a.set:
            cmd += ["--set", *a.set]
        subprocess.run(cmd, cwd=ROOT, check=True)
        review_dir.mkdir(parents=True, exist_ok=True)
        for p in keep:
            shutil.copy2(Path(tmp) / p.name, review_dir / p.name)
    after = statuses(final)

    moved = Counter((before.get(k), v) for k, v in after.items() if before.get(k) != v)
    print(f"\n{n_labels} usable decisions; status changes: " +
          (", ".join(f"{a_} -> {b}: {n}" for (a_, b), n in sorted(moved.items())) or "none (already applied)"))
    rows = [json.loads(l) for l in open(final, encoding="utf-8")]
    hv = [r for r in rows if r.get("human_verified")]
    print(f"human-verified segments in the dataset: {len(hv)} "
          f"({sum(r['status'] == 'accepted' for r in hv)} accepted, {sum(r['status'] == 'rejected' for r in hv)} rejected)")

    for page in review_dir.glob("clip_explorer_*.html"):  # show the new decisions on the explorer pages
        m = re.search(r'"recording": "([^"]+)", "t0": ([0-9.]+), "len": ([0-9.]+)', page.read_text(encoding="utf-8"))
        if m:
            rec, t0, ln = m.group(1), float(m.group(2)), float(m.group(3))
            subprocess.run([sys.executable, str(ROOT / "tools/clip_explorer.py"), "--recording", rec, "--start", str(t0),
                            "--minutes", str(ln / 60), "--out", str(page)], cwd=ROOT, check=True)

    # export rebuilt the output folder: rebuild the report, the pipeline map and the index page too
    subprocess.run([sys.executable, "-m", "asrcurate.report", "--config", str(ROOT / a.config)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
