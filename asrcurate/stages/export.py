"""Stage 7 — export the dataset.

data/output/
  audio/<lang>/<segment_id>.flac     accepted (and, optionally, review) segments, 16 kHz mono
  manifest.jsonl / manifest.parquet  one row per exported segment, full metadata
  all_segments.parquet               every segment incl. rejected, with reasons (audit trail)
  nemo/{train,dev,test}.jsonl        NeMo/Lhotse-ready manifests, all languages (multilingual training)
  languages/<lang>/                  the same dataset separated by language (monolingual training):
      {train,dev,test}.jsonl           NeMo/Lhotse manifests for that language only
      metadata.parquet                 full per-segment metadata for that language
  languages/summary.{csv,json}       per language: segments, hours, split minutes, speakers, which
                                     model wrote the transcripts and which models checked them
  (audio_filepath values are relative to data/output/ in every manifest)
  review/queue.csv, review/*.flac    the human-review queue, most informative first
  rejected.jsonl                     segment id + reasons
Splits are assigned by *global speaker*, per language, so no voice appears in two splits.
Repeated sentences (same spoken text from several clips, e.g. a scripted greeting) share a
`dup_group`; a copy that would put the same sentence in train and in dev/test is held out of
the evaluation manifests (split "held_out"), so test scores cannot be inflated by memorised text.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd

from ..common import PIPELINE_VERSION, Stage, load_audio, read_jsonl, write_flac, write_jsonl

KEEP = ["segment_id", "audio_filepath", "duration", "lang", "text", "text_normalized", "split",
        "speaker_global", "speaker_local", "source_file", "source_id", "channel", "start", "end",
        "sample_rate", "orig_sr", "orig_channels", "kind", "lang_conf", "lang_margin", "lang_top3",
        "lang_acoustic", "lang_prior", "lang_by_model", "lid_checker", "text_source", "asr_panel", "asr_tier", "hyp_texts", "jury_votes", "jury_size", "agreement", "agreement_chance_p", "verified_fraction", "verifier_state", "phonetic_cer", "agreement_cer",
        "cross_cer", "ctc_score", "ctc_oov", "ctc_whisper", "mms_frame_conf", "text_selection", "whisper_avg_logprob", "whisper_no_speech_prob",
        "whisper_compression_ratio", "chars_per_sec", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl",
        "quality_tier", "snr_db", "clip_ratio", "speech_ratio", "overlap_ratio", "noise_dbfs", "diarization", "flags",
        "status", "decision_reasons", "quality_score", "review_priority", "content_type", "filler_type", "filler_evidence", "status_before_filler", "reasons_before_filler", "quick_text", "human_verified", "human_verdict", "machine_status", "machine_reasons", "tier", "dup_group", "dup_count", "pipeline_version", "config_hash"]


class Export(Stage):
    name = "export"
    config_sections = ("export",)
    upstream = "fillers"

    def run(self, rows):
        e = self.cfg["export"]
        out = self.cfg.p("output_dir")
        work = self.cfg.p("work_dir")
        if out.exists():
            shutil.rmtree(out)  # exports are derived data: always rebuilt whole
        (out / "audio").mkdir(parents=True)
        cfg_hash = self.cfg.section_hash(*[k for k in self.cfg.raw if k != "run"])

        for r in rows:
            r["sample_rate"] = 16000
            r["hyp_texts"] = {k: h.get("text") for k, h in (r.get("hyps") or {}).items()}
            r["pipeline_version"] = PIPELINE_VERSION
            r["config_hash"] = cfg_hash
            if r["status"] != "accepted":
                r["tier"] = None          # tiers grade the accepted set only (a filler may have been accepted)

        exported = [r for r in rows if r["status"] == "accepted" or (e["include_review"] and r["status"] == "review")]
        assign_splits(exported, e["splits"], self.cfg["run"]["seed"])
        self.dup_stats = mark_duplicates(exported, e.get("dedup_min_words", 4))
        for r in exported:
            rel = Path("audio") / r["lang"] / f"{r['segment_id']}.flac"
            write_flac(out / rel, load_audio(work / r["audio_path"], start=r["start"], end=r["end"]))
            r["audio_filepath"] = str(rel)

        review = sorted([r for r in rows if r["status"] == "review"], key=lambda r: -r.get("review_priority", 0))
        (out / "review").mkdir()
        for r in review:
            rel = Path("review") / f"{r['segment_id']}.flac"
            write_flac(out / rel, load_audio(work / r["audio_path"], start=r["start"], end=r["end"]))
            r["review_audio"] = str(rel)
        with open(out / "review" / "queue.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["priority", "segment_id", "audio", "lang", "duration", "quality_score", "reasons",
                        "text", "alt_texts", "corrected_text", "verdict"])
            for r in review:
                alts = {k: v for k, v in r["hyp_texts"].items() if k != r["text_source"]}
                w.writerow([r.get("review_priority"), r["segment_id"], r["review_audio"], r["lang"], r["duration"],
                            r["quality_score"], ";".join(r["decision_reasons"]), r.get("text", ""),
                            json.dumps(alts, ensure_ascii=False), "", ""])

        # fillers and backchannels: kept, in their own folder, not mixed into the ASR training set
        fillers = [r for r in rows if r["status"] == "filler"]
        for r in fillers:
            rel = Path("fillers") / "audio" / (r.get("lang") or "unknown") / f"{r['segment_id']}.flac"
            write_flac(out / rel, load_audio(work / r["audio_path"], start=r["start"], end=r["end"]))
            r["audio_filepath"] = str(rel)
        (out / "fillers").mkdir(exist_ok=True)
        write_jsonl(out / "fillers" / "manifest.jsonl",
                    ({"audio_filepath": r["audio_filepath"], "duration": r["duration"], "text": r["text"],
                      "lang": r.get("lang"), "filler_type": r.get("filler_type"), "evidence": r.get("filler_evidence"),
                      "speaker": r.get("speaker_global"), "was": r.get("status_before_filler"),
                      "segment_id": r["segment_id"]} for r in fillers))

        slim = [{k: r.get(k) for k in KEEP} for r in exported]
        write_jsonl(out / "manifest.jsonl", slim)
        to_parquet(slim, out / "manifest.parquet")
        to_parquet([{k: r.get(k) for k in KEEP + ["hard_fail", "checks_failed", "review_reasons"]} for r in rows],
                   out / "all_segments.parquet")
        write_jsonl(out / "rejected.jsonl", ({"segment_id": r["segment_id"], "duration": r["duration"],
                                               "reasons": r["decision_reasons"]} for r in rows
                                              if r["status"] == "rejected"))
        (out / "nemo").mkdir()
        for split in ("train", "dev", "test"):
            write_jsonl(out / "nemo" / f"{split}.jsonl",
                        ({"audio_filepath": r["audio_filepath"], "duration": r["duration"], "text": r["text"],
                          "lang": r["lang"], "speaker": r["speaker_global"], "tier": r.get("tier")}
                         for r in exported if r["split"] == split))
        self.write_by_language(out, exported, slim)
        return rows

    def extra_meta(self):
        return {"duplicates": getattr(self, "dup_stats", None)}

    @staticmethod
    def write_by_language(out, exported, slim):
        """The same dataset separated by language: one folder per language with its own manifests,
        metadata and a summary row, for training or evaluating one language at a time."""
        by_lang = defaultdict(list)
        for r, s in zip(exported, slim):
            by_lang[r["lang"]].append((r, s))
        summary = []
        for lang, pairs in sorted(by_lang.items(), key=lambda kv: -sum(r["duration"] for r, _ in kv[1])):
            d = out / "languages" / lang
            d.mkdir(parents=True)
            for split in ("train", "dev", "test"):
                write_jsonl(d / f"{split}.jsonl",
                            ({"audio_filepath": r["audio_filepath"], "duration": r["duration"], "text": r["text"],
                              "lang": lang, "speaker": r["speaker_global"], "tier": r.get("tier")}
                             for r, _ in pairs if r["split"] == split))
            to_parquet([s for _, s in pairs], d / "metadata.parquet")
            rs = [r for r, _ in pairs]
            split_min = {sp: round(sum(r["duration"] for r in rs if r["split"] == sp) / 60, 1) for sp in ("train", "dev", "test")}
            writers = defaultdict(int)
            for r in rs:
                writers[r.get("text_source")] += 1
            summary.append({"lang": lang, "segments": len(rs), "hours": round(sum(r["duration"] for r in rs) / 3600, 3),
                            "train_min": split_min["train"], "dev_min": split_min["dev"], "test_min": split_min["test"],
                            "speakers": len({r["speaker_global"] for r in rs}),
                            "hours_by_tier": {t: round(sum(r["duration"] for r in rs if r.get("tier") == t) / 3600, 3)
                                              for t in sorted({r.get("tier") for r in rs if r.get("tier")})},
                            "transcripts_written_by": dict(sorted(writers.items(), key=lambda kv: -kv[1])),
                            "asr_panel": sorted({m for r in rs for m in (r.get("asr_panel") or [])})})
        (out / "languages").mkdir(exist_ok=True)
        with open(out / "languages" / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        with open(out / "languages" / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(list(summary[0]) if summary else [])
            for row in summary:
                w.writerow([json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in row.values()])


def assign_splits(rows, fractions, seed, min_eval_sec=300.0, min_speakers=3):
    """Speaker-disjoint train/dev/test per language, close to the target duration shares.

    Speakers are walked in a seeded hash order; a speaker joins test (then dev) only if it
    fits within 15% of that split's target, so one large speaker cannot swallow the split.
    A split left under half its target takes the smallest remaining speaker up to 2.5x the
    target (with few, large speakers an exact share is impossible without leaking voices).
    Languages too small to evaluate (< min_speakers or < min_eval_sec) go entirely to train.
    """
    # each speaker is assigned once, under their dominant language: a speaker who also has
    # segments in another language (code-switching, or an LID error) must not leak across splits
    spk_lang_dur = defaultdict(lambda: defaultdict(float))
    for r in rows:
        spk_lang_dur[r["speaker_global"]][r["lang"]] += r["duration"]
    by_lang_spk = defaultdict(lambda: defaultdict(float))
    for spk, d in spk_lang_dur.items():
        by_lang_spk[max(d, key=d.get)][spk] = sum(d.values())
    spk_split = {}
    for lang, spks in by_lang_spk.items():
        total = sum(spks.values())
        order = sorted(spks, key=lambda s: hashlib.sha1(f"{seed}:{lang}:{s}".encode()).hexdigest())
        if len(spks) < min_speakers or total < min_eval_sec:
            spk_split.update({s: "train" for s in spks})
            continue
        target = {k: fractions[k] * total for k in ("test", "dev")}
        filled = {"test": 0.0, "dev": 0.0}
        for s in order:
            split = next((k for k in ("test", "dev") if filled[k] + spks[s] <= 1.15 * target[k]), "train")
            spk_split[s] = split
            if split != "train":
                filled[split] += spks[s]
        for k in ("test", "dev"):
            if filled[k] < 0.5 * target[k]:
                spare = sorted((spks[s], s) for s in order if spk_split[s] == "train" and spks[s] <= 2.5 * target[k])
                if spare:
                    spk_split[spare[0][1]] = k
                    filled[k] += spare[0][0]
    for r in rows:
        r["split"] = spk_split[r["speaker_global"]]


def mark_duplicates(rows, min_words=4):
    """Group clips that say the same sentence: same phonetic key of the text (ignores spelling
    variants), at least `min_words` words. A hash join, so it scales linearly with the corpus.
    When a group has a member in train, its dev/test members are held out of evaluation."""
    from ..textnorm import phonetic_key

    groups = defaultdict(list)
    for r in rows:
        r["dup_group"], r["dup_count"] = None, 1
        t = r.get("text_normalized") or ""
        if len(t.split()) >= min_words:
            groups[(r["lang"], phonetic_key(t))].append(r)
    held = 0
    for (lang, key), rs in groups.items():
        if len(rs) < 2:
            continue
        gid = hashlib.sha1(f"{lang}:{key}".encode()).hexdigest()[:10]
        for r in rs:
            r["dup_group"], r["dup_count"] = gid, len(rs)
        if any(r["split"] == "train" for r in rs):
            for r in rs:
                if r["split"] in ("dev", "test"):
                    r["split"] = "held_out"
                    r["flags"] = list(r.get("flags") or []) + ["duplicate_text_held_out_of_eval"]
                    held += 1
    multi = [rs for rs in groups.values() if len(rs) > 1]
    return {"groups": len(multi), "clips_in_groups": sum(len(rs) for rs in multi), "held_out_of_eval": held}


def to_parquet(rows, path):
    df = pd.DataFrame(rows)
    for c in df.columns:  # nested values -> JSON strings, so any parquet reader can open it
        if df[c].map(lambda v: isinstance(v, (dict, list))).any():
            df[c] = df[c].map(lambda v: None if v is None else json.dumps(v, ensure_ascii=False))
    df.to_parquet(path, index=False)
