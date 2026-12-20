"""Evaluate Qwen3-ASR-1.7B as a third transcriber against MMS and Whisper (no pipeline changes)."""
import json, sys, time
import numpy as np, torch, yaml
P = "/content/drive/MyDrive/asrcurate_gnani"
sys.path.insert(0, P)
from asrcurate.common import load_audio
from asrcurate.textnorm import cer, phonetic_cer, script_profile, ISO3, clean
from asrcurate.stages.asr import ctc_score, MMS_ADAPTER

scripts = yaml.safe_load(open(f"{P}/configs/default.yaml"))["text"]["scripts"]
rows = [json.loads(l) for l in open("/content/work/asr/manifest.jsonl")]
live = [r for r in rows if not r["hard_fail"] and r.get("hyps", {}).get("mms") and r["hyps"].get("whisper")]
pick = []
for src in ["audio_002", "audio_004", "audio_013", "audio_036", "audio_047", "audio_059"]:   # smoke clips
    pick += [r for r in live if r["source_id"] == src][:1]
def conv(src, lang, n):
    rs = sorted([r for r in live if r["source_id"] == src and r["lang"] == lang and 5 <= r["duration"] <= 15], key=lambda r: r["segment_id"])
    return rs[:: max(1, len(rs) // n)][:n]
pick += conv("audio_033", "hi", 2) + conv("audio_024_ch0", "hi", 2) + conv("audio_017", "kn", 2) + conv("audio_070", "ta", 2) + conv("audio_077", "gu", 2)
print("clips:", len(pick), [(r["segment_id"], r["lang"]) for r in pick], flush=True)
audio = {r["segment_id"]: load_audio(f"/content/work/{r['audio_path']}", start=r["start"], end=r["end"]) for r in pick}

from qwen_asr import Qwen3ASRModel
t0 = time.time()
torch.cuda.reset_peak_memory_stats()
model = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.float16, device_map="cuda:0",
                                      max_inference_batch_size=8, max_new_tokens=512)
print(f"loaded in {time.time()-t0:.1f}s, vram {torch.cuda.max_memory_allocated()/2**30:.2f} GB", flush=True)
NAME = {"hi": "Hindi", "en": "English", "ur": "Urdu"}
out = {}
for r in pick:
    a = audio[r["segment_id"]]
    forced = NAME.get(r["lang"]) if r["lang"] in ("hi", "en") else None
    t = time.time()
    res = model.transcribe(audio=(a, 16000), language=forced)
    torch.cuda.synchronize()
    out[r["segment_id"]] = {"text": clean(res[0].text), "detected": res[0].language, "forced": forced,
                            "sec": round(time.time() - t, 2)}
    print(r["segment_id"], r["lang"], out[r["segment_id"]], flush=True)
vram = torch.cuda.max_memory_allocated() / 2**30
del model; torch.cuda.empty_cache()

from transformers import AutoProcessor, Wav2Vec2ForCTC
proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
mms = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all").cuda().eval()
results = []
for r in pick:
    iso = MMS_ADAPTER.get(ISO3[r["lang"]], ISO3[r["lang"]])
    proc.tokenizer.set_target_lang(iso); mms.load_adapter(iso)
    x = proc(audio[r["segment_id"]], sampling_rate=16000, return_tensors="pt").input_values.cuda()
    with torch.no_grad():
        lp = torch.log_softmax(mms(x).logits[0].float(), -1).cpu()
    tok = proc.tokenizer
    m, w, q = r["hyps"]["mms"]["text"], r["hyps"]["whisper"]["text"], out[r["segment_id"]]["text"]
    exp = scripts.get(r["lang"], "Latin")
    res = {"id": r["segment_id"], "lang": r["lang"], "dur": r["duration"], "mms": m, "whisper": w, "qwen": q,
           "qwen_detected": out[r["segment_id"]]["detected"], "qwen_sec": out[r["segment_id"]]["sec"],
           "qwen_script_ok_share": script_profile(q, exp)["expected_share"],
           "cer_mms_whisper": cer(m, w), "cer_mms_qwen": cer(m, q), "cer_whisper_qwen": cer(w, q),
           "pcer_mms_whisper": phonetic_cer(m, w), "pcer_mms_qwen": phonetic_cer(m, q), "pcer_whisper_qwen": phonetic_cer(w, q),
           "ctc_mms": ctc_score(lp, m, tok, tok.pad_token_id)["ctc_score"],
           "ctc_whisper": ctc_score(lp, w, tok, tok.pad_token_id)["ctc_score"],
           "ctc_qwen": ctc_score(lp, q, tok, tok.pad_token_id)["ctc_score"]}
    results.append(res)
json.dump({"vram_gb": round(vram, 2), "results": results}, open("/content/qwen_eval.json", "w"), ensure_ascii=False, indent=1)
print("DONE", flush=True)
