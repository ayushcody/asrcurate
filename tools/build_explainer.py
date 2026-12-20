"""Build the plain-language explainer page (data/output/explainer.html).

Embeds four short example clips as MP3 so the page works as one file.
Usage: python tools/build_explainer.py
"""
import base64, json, subprocess, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "accepted": "audio_024_ch1__00127950-00131150",
    "review": "audio_033__00727380-00732630",
    "filler": "audio_024_ch0__00062650-00063550",
    "rejected": "audio_033__00972230-00974480",
}


def clip_uri(row, tmp):
    dst = Path(tmp) / f"{row['segment_id']}.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(max(0.0, row["start"] - 0.15)),
                    "-t", str(row["duration"] + 0.3), "-i", str(ROOT / "data/work" / row["audio_path"]),
                    "-ac", "1", "-ar", "22050",
                    "-af", "afade=t=in:d=0.02,areverse,afade=t=in:d=0.04,areverse",
                    "-b:a", "48k", str(dst)], check=True)
    return "data:audio/mpeg;base64," + base64.b64encode(dst.read_bytes()).decode()


def main():
    rows = {}
    with open(ROOT / "data/work/fillers/manifest.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["segment_id"] in EXAMPLES.values():
                rows[r["segment_id"]] = r
    with tempfile.TemporaryDirectory() as tmp:
        clips = {k: clip_uri(rows[sid], tmp) for k, sid in EXAMPLES.items()}
    html = (ROOT / "tools/explainer_template.html").read_text().replace("__CLIPS__", json.dumps(clips))
    out = ROOT / "data/output/explainer.html"
    out.write_text(html)
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")
    import sys
    sys.path.insert(0, str(ROOT))
    from asrcurate.pipeline_view import index_page
    index_page(out.parent)  # link it from the landing page


if __name__ == "__main__":
    main()
