"""Unit tests for the pure logic: segmentation geometry, text checks, decisions, splits."""
from pathlib import Path
import numpy as np
import pytest

from asrcurate.stages.decide import PRIOR, features, score
from asrcurate.stages.export import assign_splits
from asrcurate.stages.segment import build_segments, drop_crosstalk, overlap_regions, split_long
from asrcurate.textnorm import cer, normalize, repetition_stats, script_profile

SEG = {"merge_gap_sec": 0.8, "max_sec": 30.0, "pad_sec": 0.15}


def flat(n_sec):
    return np.full(int(n_sec / 0.01), -40.0)


def test_merge_same_speaker_across_short_pause():
    segs = build_segments([(1.0, 3.0, "A"), (3.5, 6.0, "A")], flat(20), 20.0, SEG)
    assert len(segs) == 1 and segs[0]["start"] == pytest.approx(0.85) and segs[0]["end"] == pytest.approx(6.15)


def test_no_merge_across_speakers_or_long_pause():
    segs = build_segments([(1, 3, "A"), (3.2, 5, "B"), (8, 9, "B")], flat(20), 20.0, SEG)
    assert [s["spk"] for s in segs] == ["A", "B", "B"]


def test_padding_never_enters_neighbour():
    segs = build_segments([(1.0, 3.0, "A"), (3.1, 5.0, "B")], flat(10), 10.0, SEG)
    assert segs[0]["end"] <= segs[1]["start"]


def test_long_run_is_split_under_max():
    pieces = [(i * 4.0, i * 4.0 + 3.7, "A") for i in range(20)]  # 80 s of speech with 0.3 s pauses
    segs = build_segments(pieces, flat(90), 90.0, SEG)
    assert all(s["end"] - s["start"] <= 30.0 + 2 * SEG["pad_sec"] for s in segs)
    assert len(segs) >= 3


def test_split_long_without_pauses_uses_energy_minimum():
    e = flat(60)
    e[2500:2520] = -90  # quiet spot at 25 s
    parts = split_long({"start": 0.0, "end": 50.0, "spk": "A"}, e, 30.0)
    assert len(parts) == 2 and 24.5 < parts[0]["end"] < 25.5


def test_overlap_regions():
    assert overlap_regions([(0, 5, "A"), (4, 8, "B"), (10, 12, "A")]) == [(4, 5)]


def test_crosstalk_dropped_when_partner_much_louder():
    own, partner = flat(10), flat(10)
    partner[200:500] = -10  # partner talks loudly 2-5 s; our channel only hears bleed
    kept, dropped = drop_crosstalk([(2.0, 5.0)], own, partner, bleed_db=10)
    assert kept == [] and dropped > 2.5


def test_normalize_and_cer():
    assert normalize("Hello, World! १२३") == "hello world 123"
    assert cer("नमस्ते दुनिया", "नमस्ते दुनिया।") == 0.0


def test_script_profile_detects_wrong_script():
    # Kannada words written in Tamil script (a real Whisper failure on this corpus)
    sp = script_profile("அல்லியல்லு சகம்", "Kannada")
    assert sp["wrong_share"] == 1.0 and sp["dominant"] == "Tamil"
    assert script_profile("ಮತ್ತು ಇದು", "Kannada")["expected_share"] == 1.0


def test_repetition_catches_loops():
    rep = repetition_stats("I'm sorry. " * 20)
    assert rep["unique_ratio"] < 0.2 and rep["max_trigram_repeats"] > 4


def test_score_monotone_in_agreement():
    base = {"duration": 5.0, "lang_conf": 0.9, "dnsmos_ovrl": 3.0, "snr_db": 20, "ctc_whisper": -1.0,
            "mms_frame_conf": 0.9, "whisper_avg_logprob": -0.3}
    good, bad = score({**base, "agreement": 0.05}, PRIOR), score({**base, "agreement": 0.6}, PRIOR)
    assert good > 0.75 > bad
    assert features({**base, "agreement": None})["agree_missing"] == 1.0


def test_splits_are_speaker_disjoint():
    rows = [{"lang": "hi", "speaker_global": f"G{i % 12}", "duration": 5.0} for i in range(120)]
    assign_splits(rows, {"train": 0.8, "dev": 0.1, "test": 0.1}, seed=13)
    spk_split = {}
    for r in rows:
        assert spk_split.setdefault(r["speaker_global"], r["split"]) == r["split"]
    assert {"train", "dev", "test"} <= set(spk_split.values())


# ---------------------------------------------------------------- validate + decide on synthetic rows
def _row(sid, lang, mms, whisper, **kw):
    r = {"segment_id": sid, "lang": lang, "duration": 5.0, "speech_ratio": 0.9, "hard_fail": None, "flags": [],
         "lang_conf": 0.95, "lang_models_agree": True, "dnsmos_ovrl": 3.0, "snr_db": 25.0,
         "hyps": {"mms": {"text": mms, "frame_conf": 0.95, "ctc_score": -0.3, "ctc_oov": 0.0},
                  "whisper": {"text": whisper, "avg_logprob": -0.2, "no_speech_prob": 0.01,
                              "compression_ratio": 1.3, "ctc_score": -0.9, "ctc_oov": 0.0}}}
    r.update(kw)
    return r


def test_validate_and_decide_end_to_end():
    from asrcurate.common import load_config
    from asrcurate.stages.decide import Decide
    from asrcurate.stages.validate import Validate

    cfg = load_config(str(Path(__file__).parents[1] / "configs/default.yaml"))
    kn = "ಅತ್ಯಂತ ಸಹಾನುಭೂತಿಯನ್ನು ಹೊಂದಿರುವ ವ್ಯಕ್ತಿಗಳಾಗಿರುವುದರಿಂದ"
    loop = "ಹೌದು ಹೌದು ಹೌದು " * 12
    rows = [
        _row("good", "kn", kn, kn.replace("ಅತ್ಯಂತ", "ಅತ್ಯಂತಾ")),                       # near-identical
        _row("loop", "kn", loop, loop),                                                # repetition loop
        _row("script", "kn", "அவ்வரசன் சட்டத்தை அவமதித்தான்", "அவ்வரசன் சட்டத்தை"),      # Tamil text, Kannada label
    ]
    rows = Decide(cfg).run(Validate(cfg).run(rows))
    by = {r["segment_id"]: r for r in rows}
    assert by["good"]["text_source"] == "mms" and by["good"]["status"] == "accepted", by["good"]["decision_reasons"]
    assert by["loop"]["status"] == "rejected" and "repeated_words" in by["loop"]["decision_reasons"]
    assert by["script"]["status"] == "rejected" and any(x.startswith("wrong_script") for x in by["script"]["decision_reasons"])


def test_splits_close_to_target_with_large_speakers():
    # 6 large speakers (like this corpus' Hindi) + some small ones
    sizes = [350, 290, 250, 245, 220, 180] + [12] * 10
    rows = [{"lang": "hi", "speaker_global": f"S{i}", "duration": d} for i, d in enumerate(sizes)]
    assign_splits(rows, {"train": 0.8, "dev": 0.1, "test": 0.1}, seed=13)
    tot = sum(sizes)
    share = {k: sum(r["duration"] for r in rows if r["split"] == k) / tot for k in ("train", "dev", "test")}
    assert 0.6 <= share["train"] <= 0.9 and share["test"] > 0.03 and share["dev"] > 0.03, share


def test_tiny_language_all_train():
    rows = [{"lang": "te", "speaker_global": f"S{i}", "duration": 5.0} for i in range(4)]
    assign_splits(rows, {"train": 0.8, "dev": 0.1, "test": 0.1}, seed=1)
    assert {r["split"] for r in rows} == {"train"}


def test_bilingual_speaker_in_one_split():
    rows = [{"lang": "hi", "speaker_global": f"S{i % 10}", "duration": 30.0} for i in range(100)]
    rows += [{"lang": "kn", "speaker_global": "S3", "duration": 4.0}, {"lang": "kn", "speaker_global": "S7", "duration": 4.0}]
    assign_splits(rows, {"train": 0.8, "dev": 0.1, "test": 0.1}, seed=13)
    for s in ("S3", "S7"):
        assert len({r["split"] for r in rows if r["speaker_global"] == s}) == 1


def test_unit_repetition_gibberish():
    assert repetition_stats("હોડીઉક્ક્ક્ક્ક્ક્ક્ક્")["max_unit_repeats"] >= 6
    assert repetition_stats("ಅತ್ಯಂತ ಸಹಾನುಭೂತಿಯನ್ನು ಹೊಂದಿರುವ")["max_unit_repeats"] < 6


# ---------------------------------------------------------------- ASR panel
def test_panel_routes_models_by_language():
    from asrcurate.common import load_config
    from asrcurate.stages.asr import panel_for

    cfg = load_config(str(Path(__file__).parents[1] / "configs/default.yaml"))
    assert panel_for(cfg, "hi") == ["mms", "indicconformer", "whisper", "qwen", "indictranscribe"]
    assert panel_for(cfg, "kn") == ["mms", "indicconformer", "whisper", "indictranscribe"]
    assert panel_for(cfg, "en") == ["whisper", "qwen", "mms", "indictranscribe"]   # IndicConformer has no English
    assert panel_for(cfg, "brx") == ["mms", "indicconformer", "indictranscribe"]   # Whisper has no Bodo


def test_medoid_ignores_broken_model_and_counts_jury():
    from asrcurate.common import load_config
    from asrcurate.stages.decide import Decide
    from asrcurate.stages.validate import Validate

    cfg = load_config(str(Path(__file__).parents[1] / "configs/default.yaml"))
    good = "तो पहले पनीर डाल के उनको फ्राई कर लिया वो मतलब हल्का सा भुनना है बस"
    r = _row("hi4", "hi", "तो पहले पनेडालकियों को फ्राय कर लिया वो मतलब हलका सा बुनना आयबस", "हाँ " * 30)
    r["hyps"]["indicconformer"] = {"text": good, "ctc_score": -0.8, "ctc_oov": 0.0}
    r["hyps"]["qwen"] = {"text": good.replace("भुनना", "भूनना"), "ctc_score": -0.9, "ctc_oov": 0.0}
    out = Decide(cfg).run(Validate(cfg).run([r]))[0]
    assert out["text_selection"] == "consensus" and out["text_source"] == "indicconformer"   # looping Whisper is not a voter
    assert out["jury_size"] == 4 and out["jury_votes"] >= 2


def test_hyp_cache_roundtrip(tmp_path):
    from asrcurate.stages.asr import HypCache

    c = HypCache(tmp_path, "qwen", "sig-a")
    c.put([{"segment_id": "s1", "lang": "hi", "hyps": {"qwen": {"text": "नमस्ते"}}}], "qwen")
    assert HypCache(tmp_path, "qwen", "sig-a").get({"segment_id": "s1", "lang": "hi"}) == {"text": "नमस्ते"}
    assert HypCache(tmp_path, "qwen", "sig-b").get({"segment_id": "s1", "lang": "hi"}) is None   # model changed
    assert HypCache(tmp_path, "qwen", "sig-a").get({"segment_id": "s1", "lang": "ur"}) is None   # language changed


def test_consensus_prefers_agreeing_preferred_model_over_medoid():
    """One broken model must not decide between two good ones (the plain-medoid failure)."""
    from asrcurate.common import load_config
    from asrcurate.stages.validate import Validate

    cfg = load_config(str(Path(__file__).parents[1] / "configs/default.yaml"))
    ic = "હા એ તો ખોટું પેઝ ઓલું કેવાય ને કે આવે છે એમ"
    wh = "હાં એતો ખોટું પેજે વોલું કેવાઈને આવેતે યામ"
    r = _row("gu3", "gu", "ત ખો પે ઈે લુ વાઈને ે આવેથે યમ", wh)
    r["hyps"]["indicconformer"] = {"text": ic, "ctc_score": -1.0, "ctc_oov": 0.0}
    out = Validate(cfg).run([r])[0]
    assert out["text_source"] == "indicconformer", (out["text_source"], out["phonetic_cer"])


def test_checker_only_model_votes_but_never_writes():
    """A checker-only model counts towards consensus and the jury, but its text is never exported."""
    from asrcurate.common import load_config
    from asrcurate.stages.validate import Validate

    cfg = load_config(str(Path(__file__).parents[1] / "configs/default.yaml"))
    assert "indictranscribe" in cfg["asr"]["checker_only"]
    ic = "હા એ તો ખોટું પેઝ ઓલું કેવાય ને કે આવે છે એમ"
    r = _row("gu4", "gu", "ત ખો પે ઈે લુ વાઈને ે આવેથે યમ", "હાં એતો ખોટું પેજે વોલું કેવાઈને આવેતે યામ")
    r["hyps"]["indicconformer"] = {"text": ic, "ctc_score": -1.0, "ctc_oov": 0.0}
    # the checker agrees perfectly with IndicConformer and is even "better" in isolation
    r["hyps"]["indictranscribe"] = {"text": ic + " જી", "ctc_score": -0.5, "ctc_oov": 0.0}
    out = Validate(cfg).run([r])[0]
    assert out["text_source"] == "indicconformer", out["text_source"]
    # same family as the writer: reported, but neither the agreement nor a jury vote
    assert "indictranscribe" in out["phonetic_cer"]
    assert out["agreement"] == out["phonetic_cer"]["whisper"] and out["jury_votes"] == 0


def test_lid_checker_disagreement_goes_to_review_but_hindi_urdu_do_not():
    from asrcurate.common import load_config
    from asrcurate.stages.validate import Validate

    cfg = load_config(str(Path(__file__).parents[1] / "configs/default.yaml"))
    hi = "और इसके साथ मैं आपसे पूछना चाहता हूँ कि क्या फेल्यूर का डर डिसीजन को इफेक्ट करता है"
    rows = []
    for sid, top in [("bnclip", [["bn", 1.0], ["or", 0.0]]), ("urclip", [["ur", 0.62], ["hi", 0.38]])]:
        r = _row(sid, "hi", hi, hi)
        r["hyps"]["indictranscribe"] = {"text": hi, "lid_top": top}
        rows.append(r)
    out = {r["segment_id"]: r for r in Validate(cfg).run(rows)}
    assert "lid_checker_disagrees" in out["bnclip"]["review_reasons"]
    assert "lid_checker_disagrees" not in out["urclip"]["review_reasons"]
    assert out["bnclip"]["lid_checker"] == {"lang": "bn", "p": 1.0}


def test_split_at_pauses_cuts_long_audio_in_the_silence():
    import numpy as np
    from asrcurate.stages.asr import split_at_pauses
    sr = 16000
    rng = np.random.default_rng(0)
    speech = lambda s: (0.3 * rng.standard_normal(int(s * sr))).astype(np.float32)
    silence = np.zeros(int(0.4 * sr), np.float32)
    wav = np.concatenate([speech(8), silence, speech(9), silence, speech(6)])     # 23.8 s
    pieces = split_at_pauses(wav, sr, max_s=12, min_s=3)
    assert sum(len(p) for p in pieces) == len(wav)                               # nothing lost
    assert all(len(p) <= 12 * sr for p in pieces) and len(pieces) == 3
    assert abs(len(pieces[0]) / sr - 8.2) < 0.25                                   # cut inside the pause
    assert split_at_pauses(speech(5), sr) and len(split_at_pauses(speech(5), sr)) == 1


def test_human_decisions_override_the_machine(tmp_path):
    import json
    from asrcurate.stages.decide import apply_human, load_human_labels
    (tmp_path / "a.json").write_text(json.dumps({"labels": {
        "s1": {"verdict": "correct", "lang": "hi", "corrected": "फ़िल्में देख कर", "t": 2},
        "s2": {"verdict": "wrong", "t": 1},
        "s3": {"verdict": "cant_judge", "t": 1},
        "s4": {"verdict": "correct", "t": 1}}}), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"labels": {"s1": {"verdict": "minor", "t": 1}}}), encoding="utf-8")
    labels = load_human_labels(tmp_path)
    assert set(labels) == {"s1", "s2", "s4"} and labels["s1"]["verdict"] == "correct"     # newest label wins, can't-judge ignored
    r1 = {"segment_id": "s1", "status": "review", "decision_reasons": ["lid_ctc_conflict"], "lang": "ur",
          "text": "فلمیں دیکھ کر", "review_priority": 0.9}
    assert apply_human(r1, labels["s1"])
    assert r1["status"] == "accepted" and r1["lang"] == "hi" and r1["text"] == "फ़िल्में देख कर"
    assert r1["machine_status"] == "review" and r1["machine_reasons"] == ["lid_ctc_conflict"] and r1["human_verified"]
    assert "human_corrected" in r1["decision_reasons"] and "review_priority" not in r1
    r2 = {"segment_id": "s2", "status": "accepted", "decision_reasons": [], "text": "x"}
    assert apply_human(r2, labels["s2"]) and r2["status"] == "rejected" and r2["decision_reasons"] == ["human_wrong"]
    r4 = {"segment_id": "s4", "status": "rejected", "decision_reasons": ["too_short"], "text": None}
    assert not apply_human(r4, labels["s4"]) and "machine_status" not in r4   # nothing to approve without a transcript


def test_filler_and_backchannel_identifier_across_scripts():
    from asrcurate.stages.fillers import classify
    yes = {"हाँ": "backchannel", "अच्छा": "backchannel", "ठीक है": "backchannel", "હા બરાબર": "backchannel",
           "ஆமா": "backchannel", "సరే": "backchannel", "ಹೌದು": "backchannel", "হ্যাঁ": "backchannel", "ok": "backchannel",
           "ہاں جی": "backchannel", "hmmmm": "filler", "ம்ம்": "filler", "उम्म": "filler", "ಹೂಂ": "filler", "हाँ हाँ हाँ": "backchannel"}
    for text, kind in yes.items():
        assert classify(text) == kind, (text, classify(text))
    for text in ["हम", "मैं", "है", "hello", "हाँ मैं कल आऊँगा", "नमस्ते", "", "अच्छा अच्छा अच्छा अच्छा अच्छा"]:
        assert classify(text) is None, text          # content words, function words alone, too many words
    assert classify("हम", lang="hi") is None and classify("હમ", lang="gu") == "filler"   # "we" in Hindi, "hm" in Gujarati
    assert classify("சரி", lang="ta") == "backchannel" and classify("ઠીક છે", lang="gu") == "backchannel"
    assert classify("આ એ તો છે", lang="gu") is None and classify("હા એ તો છે", lang="gu") == "backchannel"


def test_filler_stage_sets_aside_only_what_is_short_or_uncertain():
    from asrcurate.common import load_config
    from asrcurate.stages.fillers import Fillers
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/default.yaml"))
    cfg["fillers"]["quick_decode"] = False
    hyp = lambda t: {"text": t}  # noqa: E731
    base = {"duration": 0.9, "start": 0, "end": 0.9, "lang": "hi", "text_source": "indicconformer"}
    rows = [
        {**base, "segment_id": "a", "status": "review", "decision_reasons": ["agreement_near_chance"], "text": "हाँ",
         "hyps": {"indicconformer": hyp("हाँ"), "mms": hyp("हां")}},                        # 2 models: moves
        {**base, "segment_id": "b", "status": "rejected", "decision_reasons": ["distorted_speech"], "text": "हाँ",
         "hyps": {"indicconformer": hyp("हाँ"), "mms": hyp("हाँ")}},                        # unusable audio: stays
        {**base, "segment_id": "c", "status": "rejected", "decision_reasons": ["low_confidence_score"], "text": "अच्छा",
         "hyps": {"indicconformer": hyp("अच्छा"), "mms": hyp("मच्छर")}},                    # one model only: stays
        {**base, "segment_id": "d", "status": "accepted", "decision_reasons": [], "text": "अच्छा",
         "hyps": {"indicconformer": hyp("अच्छा"), "mms": hyp("अच्छा")}},                    # accepted: tagged only
        {**base, "segment_id": "e", "status": "review", "decision_reasons": ["lid_uncertain"], "text": "हाँ", "human_verified": True,
         "hyps": {"indicconformer": hyp("हाँ"), "mms": hyp("हाँ")}},                        # a person decided: untouched
        {**base, "segment_id": "f", "status": "review", "decision_reasons": ["lid_uncertain"], "text": "हम कल आएँगे",
         "hyps": {"indicconformer": hyp("हम कल आएँगे"), "mms": hyp("हम कल आएँगे")}},        # a sentence: speech
    ]
    out = {r["segment_id"]: r for r in Fillers(cfg).run(rows)}
    assert out["a"]["status"] == "filler" and out["a"]["status_before_filler"] == "review" and out["a"]["decision_reasons"] == ["backchannel_only"]
    assert out["b"]["status"] == "rejected" and out["b"]["content_type"] == "backchannel"
    assert out["c"]["status"] == "rejected" and out["c"]["filler_evidence"] == "one_model"
    assert out["d"]["status"] == "accepted" and out["d"]["filler_type"] == "backchannel"
    assert out["e"]["status"] == "review"
    assert out["f"]["status"] == "review" and out["f"]["content_type"] == "speech"


def test_speaker_check_flags_mixed_and_overlapping_segments(tmp_path):
    from asrcurate.speakercheck import check
    # Sortformer: speaker 0 talks 0-10 s, speaker 1 talks 10-20 s and again 4-6 s (overlap),
    # plus a 0.1 s blip from a spurious speaker 2 that must be folded away
    (tmp_path / "rec.rttm").write_text(
        "SPEAKER rec 1 0.0 10.0 <NA> <NA> speaker_0 <NA> <NA>\n"
        "SPEAKER rec 1 10.0 10.0 <NA> <NA> speaker_1 <NA> <NA>\n"
        "SPEAKER rec 1 4.0 2.0 <NA> <NA> speaker_1 <NA> <NA>\n"
        "SPEAKER rec 1 15.0 0.1 <NA> <NA> speaker_2 <NA> <NA>\n")
    row = lambda sid, s, e, spk: {"segment_id": sid, "source_id": "rec", "diarization": "ecapa", "start": s,  # noqa: E731
                                 "end": e, "speaker_local": spk, "review_reasons": [], "hard_fail": None}
    rows = [row("clean", 0.0, 3.5, "S0"), row("overlap", 3.0, 7.0, "S0"), row("mixed", 7.0, 13.0, "S0"),
            row("other", 14.0, 19.0, "S1")]
    cfg = {"min_share": 0.05, "max_other_share": 0.2, "max_overlap_share": 0.1, "flag_overlap_share": 0.05}
    stats = check(rows, tmp_path, cfg)
    by = {r["segment_id"]: r for r in rows}
    assert by["clean"]["review_reasons"] == [] and by["clean"]["speaker_overlap_share"] == 0
    assert by["overlap"]["review_reasons"] == ["overlap_detected"]
    assert by["mixed"]["review_reasons"] == ["speaker_mixed"] and by["mixed"]["speaker_other_share"] == 0.5
    assert by["other"]["sortformer_speaker"] == "speaker_1" and by["other"]["sortformer_agrees"]
    assert "speaker_2" not in {r["sortformer_speaker"] for r in rows} and stats["checked"] == 4


def test_escalation_settles_only_clear_accepts(monkeypatch):
    """Cheap tier: a segment is settled only when accepted with a margin and long enough;
    English (skip_langs) and segments with no deferred model are never escalated."""
    from asrcurate.common import load_config
    from asrcurate.stages import asr as asr_mod, decide, validate

    cfg = load_config(str(Path(__file__).parents[1] / "configs/default.yaml"))
    esc = cfg["asr"]["escalation"]
    bar = cfg["decide"]["accept_score"] + esc["margin"]
    verdict = {"clear": ("accepted", bar + 0.01, 5.0), "thin": ("accepted", bar - 0.01, 5.0),
               "short": ("accepted", 0.99, 1.0), "review": ("review", 0.5, 5.0), "eng": ("review", 0.5, 5.0)}

    class Fake:
        def __init__(self, cfg):
            pass

        def run(self, rows):
            for r in rows:
                r["status"], r["quality_score"], _ = verdict[r["segment_id"]]
            return rows

    monkeypatch.setattr(validate, "Validate", Fake)
    monkeypatch.setattr(decide, "Decide", Fake)
    rows = [{"segment_id": k, "lang": "en" if k == "eng" else "kn", "duration": d, "hard_fail": None}
            for k, (_, _, d) in verdict.items()]
    t = asr_mod.Transcribe.__new__(asr_mod.Transcribe)
    t.cfg = cfg
    deferred, skip = set(esc["models"]), set(esc["skip_langs"])
    later = lambda r, m: m in deferred and r["lang"] not in skip  # noqa: E731
    assert t.unresolved(rows, rows, esc, later) == {"thin", "short", "review"}


def test_duplicate_sentences_are_grouped_and_kept_out_of_eval():
    from asrcurate.stages.export import mark_duplicates
    mk = lambda sid, text, split: {"segment_id": sid, "lang": "hi", "text_normalized": text, "split": split, "flags": []}  # noqa: E731
    rows = [mk("a", "यह काफ़ी अच्छा लगा मुझे", "train"),
            mk("b", "यह काफी अच्छा लगा मुझे", "test"),          # same sentence, spelling variant (nukta)
            mk("c", "हाँ", "test"),                          # too short to count as a repeated sentence
            mk("d", "बिल्कुल अलग वाक्य है यह", "dev")]
    stats = mark_duplicates(rows, min_words=4)
    assert rows[0]["dup_group"] == rows[1]["dup_group"] is not None and rows[0]["dup_count"] == 2
    assert rows[1]["split"] == "held_out" and rows[0]["split"] == "train"
    assert rows[2]["dup_group"] is None and rows[3]["split"] == "dev"
    assert stats == {"groups": 1, "clips_in_groups": 2, "held_out_of_eval": 1}


def test_tiers_grade_only_accepted_segments():
    from asrcurate.stages.decide import assign_tiers
    rows = [{"status": "accepted", "agreement_cer": 0.04}, {"status": "accepted", "agreement_cer": 0.2},
            {"status": "accepted", "agreement_cer": 0.6}, {"status": "accepted", "agreement_cer": 0.6, "human_verified": True},
            {"status": "review", "agreement_cer": 0.01}]
    assign_tiers(rows, {"silver": 0.30, "gold": 0.10})
    assert [r["tier"] for r in rows] == ["gold", "silver", "bronze", "human", None]


def test_tamil_gets_no_gold_tier():
    from asrcurate.stages.decide import assign_tiers
    bands = {"gold": 0.10, "silver": 0.30, "by_lang": {"ta": {"gold": None, "silver": 0.10}}}  # strict variant
    rows = [{"status": "accepted", "lang": "ta", "agreement_cer": 0.02},
            {"status": "accepted", "lang": "ta", "agreement_cer": 0.20},
            {"status": "accepted", "lang": "hi", "agreement_cer": 0.02}]
    assign_tiers(rows, bands)
    assert [r["tier"] for r in rows] == ["silver", "bronze", "gold"]


def test_language_rescue_confirms_label_backed_by_recording():
    from asrcurate.langrescue import rescue
    cfg = {"enabled": True, "clean_min_conf": 0.95, "clean_min_sec": 2.0, "min_source_sec": 30,
           "min_source_share": 0.9, "checker_min_p": 0.9, "max_agreement_cer": 0.25}
    clean = [{"source_id": "s", "lang": "ta", "hard_fail": None, "checks_failed": [], "lang_models_agree": True,
              "lang_conf": 0.99, "duration": 10.0, "flags": [], "review_reasons": []} for _ in range(4)]
    agree = {"source_id": "s", "lang": "ta", "hard_fail": None, "checks_failed": [], "lang_models_agree": False,
             "lang_conf": 0.6, "duration": 3.0, "flags": [], "review_reasons": ["lid_models_disagree"],
             "lid_checker": {"lang": "ta", "p": 0.97}, "agreement": 0.1}
    wrong = dict(agree, lang="te", flags=[], review_reasons=["lid_ctc_conflict"])
    other = dict(agree, flags=[], review_reasons=["lid_models_disagree", "low_snr"])   # not language-only
    rescue(clean + [agree, wrong, other], cfg, {})
    assert agree["review_reasons"] == [] and "lid_rescued_by_recording" in agree["flags"]
    assert wrong["review_reasons"] == ["lid_relabel_candidate"] and wrong["lang_suggested"] == "ta"
    assert other["review_reasons"] == ["lid_models_disagree", "low_snr"]
