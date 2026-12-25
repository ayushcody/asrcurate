# asrcurate: a multilingual ASR dataset curation pipeline

asrcurate turns unlabelled, multilingual, conversational audio into a supervised ASR dataset. The output has:

- single-speaker, single-channel segments;
- a transcript for each segment, checked by other models;
- the spoken language;
- full metadata;
- a confidence score that sorts every segment into **accepted**, **human review** or **rejected**, always with named reasons.

It was built for the Gnani.ai *Data + Solutions* assignment and run end to end on the 82 provided recordings (5.51 h).

**Start here:** the live site **https://asr.ayushchougula.in** has a plain-language walkthrough, a 2-minute narrated film that follows one real clip through every step, the answers to Q1 to Q7, the results, and the listenable review queue and blind audit pages.

**What is in this repository:** the pipeline code (`asrcurate/`), tools, tests, configs, the Colab notebook for the GPU stages, and the benchmark and experiment results. The recordings, transcripts and generated pages built from them belong to the assignment's sample data and are not published here; they live on the site above and in the dataset zip that was submitted. Charts from the run report are in `docs/charts/`.

**Before you use this data:**

- **Licence:** MMS, one of the models used here, is **non-commercial** (CC-BY-NC-4.0). It checks every clip and wrote 52 of the 1,546 accepted ones. A company needs a licence from Meta or a replacement (see the model licence table below).
- **Train on gold and silver:** 4.13 h, 1,344 clips. Leave out bronze (0.34 h), where about 47% word error is expected. Bronze clips are still in the dataset, marked by `tier`.
- **Checked by models, not yet by people:** only 17 accepted clips have been checked by a person, 14 Hindi and 3 labelled Marathi. Kannada, the largest language, still needs a human check.

## Results on the provided data

The input was 82 WAV files totalling 5.51 h: 19 conversations (5–31 min each, 44.1/48 kHz, 5 of them stereo with one speaker per channel) and 63 short clips (0.4–18 s). The full run report is in [`data/output/report/report.md`](data/output/report/report.md), and the whole pipeline, with a language selector showing which model hears each language, is drawn in [`data/output/report/pipeline.html`](data/output/report/pipeline.html) (open [`data/output/index.html`](data/output/index.html) for every page).

| | segments | hours |
|---|---:|---:|
| speech segments after VAD and diarization | 2,266 | 5.01 |
| **accepted**: model-checked transcript, exported | **1,546** | **4.47** |
| **review**: human queue, sorted by informativeness | 223 | 0.30 |
| **filler / backchannel**: "haan", "accha", "hmm"..., kept apart, not thrown away | 124 | 0.03 |
| **rejected**, each with a named reason | 373 | 0.22 |

| language | writer · checkers | accepted h | review h | filler min | rejected h |
|---|---|---:|---:|---:|---:|
| Kannada | IndicConformer · MMS, Indic-Transcribe, Whisper* | 1.67 | 0.06 | 0.0 | 0.00 |
| Hindi | IndicConformer · MMS, Indic-Transcribe, Whisper*, Qwen3-ASR* | 0.94 | 0.02 | 0.6 | 0.00 |
| Bengali | IndicConformer · MMS, Indic-Transcribe, Whisper* | 0.76 | 0.03 | 0.2 | 0.00 |
| Gujarati | IndicConformer · MMS, Indic-Transcribe, Whisper* | 0.61 | 0.07 | 0.5 | 0.08 |
| Tamil | IndicConformer · MMS, Indic-Transcribe, Whisper* | 0.48 | 0.06 | 0.2 | 0.02 |

\* only on segments the cheap tier cannot settle (escalation, §5).

![Which model writes and which checks, per language](docs/charts/pipeline_routing.png)

The other detected languages (Telugu, Marathi, Urdu, Assamese, Malayalam, Punjabi, Sindhi, Nepali, English) add up to under 0.2 h, mostly short, low-confidence segments. Each language is also exported on its own (`data/output/languages/<lang>/`, §3).

- **Model accuracy is measured against human transcripts**, on a FLEURS sample (§Q4): IndicConformer, the writer, has 9–15% WER in Hindi, Kannada, Gujarati, Bengali, Telugu and Marathi (27% in Tamil), about half of MMS's error; Whisper is unusable for Indian-language text. Indic-Transcribe is best everywhere, by 0.5–3.6 points, and is used as a checker only, for licence reasons (Q3).
- **One specialist writes, the others check.** IndicConformer writes 1,466 of the 1,546 accepted segments (4.28 of 4.47 h). The fallbacks write only where the other models agree with each other against it: MMS 52 segments, Whisper 22, Qwen3-ASR 6 (English). Every run added evidence:

  | run | models | accepted h | review h | rejected h |
  |---|---|---:|---:|---:|
  | first | MMS-1B-all, Whisper large-v3 | 1.66 | 2.31 | 1.04 |
  | second | + IndicConformer-600M, + Qwen3-ASR-1.7B (Hindi, English) | 3.90 | 0.45 | 0.67 |
  | final | + Indic-Transcribe (checker, language vote), model families, IndicConformer long-segment guard, filler stage, Sortformer speaker check | **4.39** | **0.35** | 0.24 |
  | final, escalation on | Whisper and Qwen3-ASR only on the 639 segments the cheap tier cannot settle: 60% less ASR compute | 4.39 | 0.35 | 0.24 |
  | **final, + four experiments** | dropped-opening-words repair, recording-level language rescue, Tamil tier rule, broken-input handling (§6) | **4.47** | **0.30** | **0.22** |

- **Every model earns its compute, and that is measured.** Removing one model at a time and re-running validate + decide on the cached results ([ablation](experiments/ablation/results.md)) priced each one. Whisper took **51% of all decode time** and, on Indian languages (where its WER is 50–106%), moved only 0.08 h of decisions. Indic-Transcribe costs 15% and pays for itself: without its language check 0.17 h more is lost and mislabelled clips get through. So the slow checkers, Whisper and Qwen3-ASR, now run **only on the segments the cheap tier cannot settle** (§5): **0.72 h of 4.91 h**. Result: **the same decision on all 2,266 segments for 60% less ASR decode time** (110 vs 275 min on an M4). IndicConformer's two decoding modes were benchmarked as well: RNNT is 0.5–2.8 WER points better than CTC in 6 of 7 languages for 1.3× the time, so RNNT stays.

  ![Accepted hours against decode time for each panel configuration](experiments/ablation/cost_vs_accepted.png)

- **The accepted set is graded, and each grade has a measured error rate.** Agreement only means something if it predicts accuracy, so that was measured ([calibration](experiments/calibration/results.md)). 272 FLEURS clips with human transcripts were mixed with background noise cut from these calls (10, 5 and 0 dB), transcribed by the writer and its checker exactly as in the pipeline, and the checker disagreement compared with the writer's true WER. It rises steadily: **11.5% WER where the two agree within 5% CER, 16% at 5–10%, 20–25% at 10–30%, over 50% beyond 30%**. Every accepted segment now carries a `tier`; all tiers stay accepted, and a trainer can weight or filter by it:

  | tier | rule (native-script CER to the closest independent checker) | segments | hours | expected WER* |
  |---|---|---:|---:|---:|
  | gold | ≤ 0.10 (none for Tamil) | 285 | 0.84 | ~15% |
  | silver | 0.10–0.30 (Tamil: ≤ 0.30) | 1,059 | 3.29 | ~23% |
  | bronze | > 0.30 | 202 | 0.34 | ~47% |

  \* From the calibration curve applied to each segment; whole accepted set ~24%. A rough estimate in both directions: read speech makes it optimistic, colloquial spelling variants on calls make native-script CER (and so this estimate) pessimistic. The blind audit (Q4) is the real measurement. Comparing the models' transcripts on bronze segments supports the grade: about half look fine with a garbled checker, the other half lost a few words at the start, which the coarser phonetic accept test let through. **For training, use gold + silver (4.13 h) and leave out bronze.** Tamil gets no gold: its writer has ~26% WER even where the models agree within 0.10 (other languages 9–13%), the only language whose curve clearly differs (permutation test p = 0.003, offset +11.6 points). A Tamil clip graded gold would be worse than another language's silver, so Tamil tops out at silver, and Tamil silver is really ~28%, not 23%. Bengali's grade carries little information: its checker (MMS) makes more Bengali mistakes than the writer, so agreement barely tracks accuracy there (ρ 0.02). Separate bands for the other languages were tested and rejected: their differences are within the noise of 33–44 clips per language.

  ![Writer WER against checker disagreement on FLEURS with call noise](experiments/calibration/agreement_vs_wer.png)

- **Accepted transcripts agree across independent models far beyond chance.** Median phonetic CER 0.050. Every accepted segment agrees better than 99.7% of *mismatched* segment pairs in its language (`agreement_chance_p ≤ 0.003`). With the full panel on every segment, 989 of the then 1,493 accepted were confirmed by two or three other model families; with escalation (below) the easy ones stop at one confirmation (MMS), so 102 now carry two or three. The decisions are identical; only the redundant evidence on clear segments is no longer paid for. A model never confirms its own family: Indic-Transcribe's agreement does not count for IndicConformer's text.
- **A long-segment failure was found and fixed.** On segments over 15 s IndicConformer's decoder sometimes skipped whole stretches of speech (12–20% of them). The checks caught every one, but the transcript then fell back to MMS. These segments are now also decoded in pieces split at pauses, used only when the whole-segment text comes out clearly shorter: 70 segments, 0.46 h; on the affected ones, CER against Indic-Transcribe fell from 0.69 to 0.06, and IndicConformer now writes 63 of them instead of MMS.
- **A second dropped-words failure was found and fixed: the writer sometimes loses the opening words.** Comparing the models' transcripts on bronze segments showed IndicConformer starting a few words late on some 10–30 s segments, while MMS and Indic-Transcribe both heard the opening. The long-segment guard missed it because only 15–25% of the text is lost. A new check aligns the writer's text inside each checker's and measures what the checkers heard before the writer's first (or after its last) word; it fires only when at least two models, one outside the writer's family, hear ≥ 6 extra characters (≥ 0.6 s), and only when forcing the alignment to the edge really costs more (a word missing in the middle otherwise fakes an edge gap). Flagged segments over 8 s are re-decoded in ≤ 8 s pieces split at pauses, and the new text is kept only if the gap is gone, agreement with the independent checkers is no worse, and it is at most 1.5× longer (no words pulled in from the neighbouring turn). Of 34 flagged, **24 were repaired**: in every one the recovered opening matches what MMS heard (e.g. one Hindi segment regained a missing seven-word opening and moved from bronze to gold). 7 review segments became accepted; 6 that could not be repaired, including 2 previously accepted, now go to review as `writer_edge_truncated`. On 50 unaffected control segments the piece-wise decode changed nothing that mattered (mean agreement −0.02), and padding the segment edges with extra audio, the obvious alternative, was tested and dropped: it emptied or shortened about one decode in four.
- **Splits:** train / dev / test = 215.1 / 24.2 / 28.8 min (1,131 / 184 / 231 clips), speaker-disjoint (82 linked speakers, none in more than one split). Because no speaker appears in two splits, test has more speakers (34) than train (27), with dev at 21: test drew many speakers with few short clips.
- **Noisy audio was kept where the models agreed:** 0.19 h of accepted segments are in the `noisy` tier and would have been thrown away by a plain DNSMOS filter.
- **Language resolution:** the 502 segments whose acoustic LID was not unanimous were re-scored by the MMS adapter vote, and 83 relabelled with 2-of-3 agreement. Indic-Transcribe's own language ID, a fourth vote, then sent 32 more segments to review, 29 of them labelled Telugu: it hears Tamil or Kannada in them. It also caught the pipeline's own mistakes: 12 segments the adapter vote moved from Tamil to Telugu, which it hears as Tamil (p ≈ 1.0).
- **Fillers and backchannels are set aside, not thrown away.** "haan", "accha", "hmm", "હા બરાબર", "ஆமா"… are real speech, but one or two words are too short to verify and poor plain-ASR training data, so they used to be rejected or queued. A filler stage now recognises them in any script (romanized lexicon, language-aware: "हम" is "we" in Hindi but "hmm" in Gujarati script) and moves them to `data/output/fillers/`: **124 clips from 26 speakers**, 94 of them under 1 s, which no model had heard before; those get one quick IndicConformer pass in the speaker's own language first. Only "too short / too uncertain" outcomes move; distorted or overlapped audio stays rejected, and 19 model-checked one-word replies stay accepted, tagged `content_type=backchannel`.
- **The review queue is mostly language questions**, which are worth a human's time:
  - 102 clips with a language doubt (a clip can carry several reasons): 60 flagged as relabel candidates by the recording-level check, 31 where the text-based language vote conflicts with the acoustic one, 26 where the LID models disagree, 8 with uncertain LID, 7 where Indic-Transcribe disagrees.
  - 61 in the score/agreement gray band, just short of the accept threshold (29 in the score review band, 32 with agreement above the accept threshold), plus 3 more with near-chance or partial verification.
  - 31 where a second diarizer hears heavy overlap and 27 that span a turn change (see "Who is speaking, measured" below).
  - 9 speaking-rate outliers, 9 with digits to verbalise, 4 code-mixed with Latin script, 4 where the writer lost its opening or closing words, 3 with low Whisper confidence.
  - The 373 rejected clips: 141 too short, 127 with a low confidence score, 81 with distorted speech, and the rest spread over language conflicts, overlap and other vetoes (again, a clip can have several reasons).
- **Who is speaking, measured.** The 5 stereo calls, mixed to mono, give this corpus its own diarization ground truth. On them, NVIDIA's Streaming Sortformer gives 4× less speech to the wrong speaker than our ECAPA diarizer on the calls as recorded (0.2% vs 0.8%), and 12× less on a fast-turn stress test (0.7% vs 8.4%). It runs at 0.18× real time on an M4 GPU with 1 s latency, so live speaker separation is feasible on a laptop. It now re-checks every mono-call segment: it agrees with the speaker label on 96% (1,471 of 1,529), sent 38 segments spanning a turn change and 55 with heavy overlap to review, and flagged 62 accepted segments (8.2 min) with light overlap for training filters (§Q1).

### What the data taught the pipeline

Every one of these was found by inspecting this run's outputs, and fixed in code with a test:

| finding | evidence | fix |
|---|---|---|
| Cross-model CER in native script is a poor agreement measure for Indian languages | Pairs where both models are clearly right still score 0.2–0.4 CER: the verifier's misspellings (vowel length, gemination), word splits, and English words written in Latin by one model and transliterated by the other | Agreement is measured on a **phonetic key**: romanize, then compare consonant skeletons. Thresholds are anchored to a per-language **null distribution** of mismatched pairs (1st percentile 0.57–0.62) |
| Whisper cannot finish long segments in Indian languages | 259 of 1,947 outputs (13%, median 18.8 s) end mid-character at the 448-token decoder limit | Truncation is detected; agreement uses a prefix match with coverage; the CTC score of truncated text is discarded |
| A failed verifier was rejecting good transcripts | Whisper loops ("ನಾವು ನಾವು ನಾವು…") pushed clean MMS transcripts to reject | Loops are trimmed and compared on the valid part; a verifier with nothing usable means *no evidence* (review), not disagreement |
| Numbers break text comparison and training text | "1610" vs "ಹದ್ನಾರು ಹತ್ತು"; 25 segments with digits had been accepted | `digits_need_verbalization` always goes to review |
| A DNSMOS OVRL filter would discard useful data | 10% of segments, half of two noisy recordings, whose speech scores SIG ≈ 3.0 | Veto distorted speech only; tier the rest |
| Speaking-rate veto fired on backchannels | 1–2 s "হা" ("haa") | Minimum-rate veto applies only to ≥ 2 s of speech |
| Gibberish check missed multi-codepoint loops | "ક્ક્ક્ક્…" (consonant + virama repeated) | Repeated 1–4 character units are detected |
| Edited stage code was silently reusing stale caches | `validate` skipped after a code change | A hash of each stage's source code is part of the cache fingerprint |
| A greedy split overshot and leaked speakers | Test split took 20% in Kannada; 6 bilingual speakers ended up in two splits | Tolerance-based speaker assignment, one split per speaker under their dominant language |
| A two-model setup cannot tell which model is wrong | 2.31 h in review, mostly segments where Whisper truncated or looped, so the MMS transcript had no usable cross-check | A per-language **panel** of independent models; review fell to 0.45 h, and to 0.34 h with the fifth |
| A plain medoid lets a broken model decide | With one garbage hypothesis, the medoid picks between the two good ones by their distance to the garbage: a Gujarati segment kept Whisper's misspelled text over IndicConformer's clean one | **Consensus** selection: the hypothesis most other models agree with, ties broken by the language's best model on the panel leaderboard |
| Agreement on one-word backchannels is not evidence | 9 short Telugu segments agreed perfectly, but random Telugu pairs agree too (1st percentile 0.18) | Accepting needs agreement beyond chance (`agreement_chance_p ≤ 0.01`); the null takes the closest of all verifiers, exactly like the metric |
| Rejecting what can't be verified also threw away real conversation | 94 clips under 1 s and 33 one- or two-word replies ("haan", "accha", "hmm") were rejected or queued; a lexicon of the obvious words also misfired, since "हम" ("we") romanizes like "hmm" | A filler stage: script-free lexicon, language-aware, a quick decode for clips no model had heard, and a second model's agreement before anything moves; they get their own outcome and folder |
| Qwen3-ASR knows only Hindi among Indian languages | On 12 of 12 non-Hindi clips it wrote Devanagari or romanised text ([evaluation](experiments/qwen3_asr_eval.json)) | Qwen votes on Hindi and English only (`asr.qwen.languages`) |
| IndicConformer is slower on a GPU than on a CPU | Its RNNT decoder makes one small ONNX call per token: about 1× real time on a T4, 30× on a 10-core CPU | Each model runs where it is fastest; a per-model hypothesis cache merges the results |
| Two strong models can be one voter | IndicConformer and Indic-Transcribe sit at a median phonetic distance of **0.0** in Kannada and Hindi, against 0.05–0.30 to every other model: too close to be independent evidence | `asr.families`: a writer is never verified by its own family, a family adds at most one jury vote, and the leaderboard ignores family members |
| The best model is not always usable | Indic-Transcribe has the lowest word error in every language benchmarked (§Q4), but its licence makes any model trained on its output a derivative | It checks and identifies languages; it never writes (`asr.checker_only`), with a test pinning that |
| Most "Telugu" was not Telugu | Indic-Transcribe's own language ID heard Tamil on 28 and Kannada on 6 of the segments labelled Telugu, nearly all already in review or rejected | A fourth language vote: a confident disagreement (≥ 0.9) sends the segment to review (`lid_checker_disagrees`); Hindi/Urdu count as one spoken language |
| A decoder can quietly drop speech on long input | On segments over 15 s, IndicConformer's text was under 60% of Indic-Transcribe's length on 12–20% of them (3% at 5–15 s): whole stretches skipped | Long segments are also decoded in pieces split at the quietest frames; the pieces win only when the whole-segment text is clearly shorter (`asr.indicconformer.long_form`). 70 segments; CER vs Indic-Transcribe 0.69 → 0.06 on the affected ones |
| Agreement with the panel is not accuracy | The ground-truth-free leaderboard put MMS closest to the panel in Kannada and Gujarati; FLEURS puts its WER at twice IndicConformer's | The order of preference follows measured WER (`asr.primary`); Qwen3-ASR now writes English (2.1% vs Whisper's 3.9%) |


---

## 1. Pipeline at a glance

```
raw audio ──► ingest ──► segment ──► quality ──► lid ──► asr ──► validate ──► decide ──► fillers ──► export
             (CPU)       (CPU)       (CPU)       (GPU) (GPU+CPU)  (CPU)        (CPU)       (CPU+GPU)   (CPU)
```

```mermaid
flowchart LR
  A[Raw recordings] --> B[Ingest<br/>16 kHz, stereo split]
  B --> C[Segment<br/>Silero VAD + ECAPA speakers]
  C -- under 1 s --> X1([too short])
  C --> D[Quality<br/>DNSMOS, SNR, clipping]
  D -- distorted --> R([Rejected])
  D --> E[Language ID<br/>MMS-LID + VoxLingua + speaker prior]
  E --> F{Route by language}
  F -- 22 Indian languages --> G1[IndicConformer writes]
  F -- English --> G2[Qwen3-ASR writes]
  G1 & G2 --> H[Checkers: MMS, Whisper,<br/>Indic-Transcribe, Qwen on Hindi]
  H --> V[Validate<br/>script, loops, rate, CTC alignment, agreement]
  V -- hard fail --> R
  V --> K[Decide<br/>score, chance gate, families, human labels]
  K -- uncertain --> Q([Review: a person decides])
  K -- low confidence --> R
  K --> FL[Fillers<br/>haan, accha, hmm...]
  X1 -. quick IndicConformer pass .-> FL
  R -. filler-only .-> FL
  Q -. filler-only .-> FL
  FL --> FF([fillers/ kept apart])
  FL --> X[Export<br/>speaker-disjoint splits, one folder per language]
```

The interactive version, `data/output/report/pipeline.html` (generated by a run; also on the live site), has a language selector: for each of the 23 languages it shows the stage flow with every branch sized by hours, the exact model panel (who writes, who checks, who cannot hear it) with each model's measured FLEURS error rate, who actually wrote the accepted text, and the outcome with its reasons.

| stage | what it does | main tools |
|---|---|---|
| **ingest** | Probes every file: sample rate, channels, bit depth, clipping, sha1. Splits stereo into two speakers when the channels are independent, otherwise downmixes. Removes DC offset and resamples to 16 kHz mono FLAC. | soundfile, soxr (VHQ) |
| **segment** | Runs VAD, then diarization, and keeps single-speaker utterances of 1–30 s. Stereo channels get crosstalk removal against the partner channel. Overlapped speech is rejected. Speakers are linked across recordings. | Silero VAD (ONNX), pyannote *community-1* or an ECAPA-cluster fallback, SpeechBrain ECAPA |
| **quality** | Per segment: DNSMOS P.835 (SIG/BAK/OVRL), SNR against the recording's own noise floor, and clipping. Assigns a quality tier. Vetoes only distorted speech. | DNSMOS ONNX |
| **lid** | Fuses two acoustic LID models, restricted to the candidate languages, and adds a speaker-level prior for short turns. | MMS-LID-256, VoxLingua107-ECAPA |
| **asr** | Resolves ambiguous languages with MMS adapter re-scoring, then a per-language panel of four or five models transcribes each segment: one specialist writes, the others check. Every transcript is scored by CTC forced alignment. A per-model hypothesis cache lets each model run on the machine where it is fastest. The slow checkers (Whisper, Qwen3-ASR) run only on segments the cheap tier cannot settle (escalation). | MMS-1B-all (CTC, per-language adapters), IndicConformer-600M (Conformer-RNNT, ONNX, long-segment guard), Whisper large-v3 (CTranslate2, batched beam 5), Qwen3-ASR-1.7B (LLM decoder), Indic-Transcribe-core (Canary, checker and language vote) |
| **validate** | Chooses the transcript of record, then runs about 20 named checks: hallucination, repetition, script, speaking rate, cross-model agreement, acoustic support and language consistency. | jiwer-style CER, Unicode script tables |
| **decide** | Applies vetoes, then a logistic confidence score, then three bands. The score can be calibrated on a gold set. | numpy, scikit-learn (calibration) |
| **fillers** | Finds filler sounds and backchannels ("hmm", "haan", "accha", "ok", "āmā"…) in any script through a romanized lexicon. Clips under 1 s get a quick decode in the speaker's own language first. Rejected or review segments that are only fillers move to their own outcome and folder; usable-audio vetoes are never overridden. | IndicConformer-600M (quick pass), ISO 15919 romanization |
| **export** | Writes FLAC by language, Parquet/JSONL metadata, NeMo/Lhotse manifests with speaker-disjoint splits, a review queue and a full audit trail. | pandas, pyarrow |

Every stage reads the previous stage's `manifest.jsonl` and writes its own, together with a `_meta.json` recording:

- the pipeline version;
- a hash of the config sections it uses;
- a hash of its input manifest.

A stage reruns only when one of those changes, so changing a validation threshold reruns `validate → export` in seconds without touching the GPU stages. Rejected segments are never dropped from the manifests: they carry `hard_fail` / `checks_failed` and the stage that rejected them, so the report accounts for every second of input.

---

## 2. Answers to the seven questions

### Q1. How do you segment long conversational audio into usable utterances?

**Goal:** segments that each hold one speaker, contain real speech, are 1–30 s long (Whisper's window and the usual ASR training range), and are cut at pauses, never mid-word.

1. **Use the channel structure first.** Five of the recordings are stereo with one speaker per channel: inter-channel correlation |r| ≤ 0.3 and both channels active. Splitting them gives perfect speaker separation for free. Each channel is then cleaned of *crosstalk*: speech that is more than 10 dB quieter than the same moment on the partner channel is the other speaker bleeding through, and is dropped. Correlated stereo is downmixed.
2. **VAD** (Silero, threshold 0.5, min speech 250 ms, min silence 300 ms) finds speech regions. **Diarization** finds who spoke when.
   - The default is pyannote *speaker-diarization-community-1*.
   - That model is gated on Hugging Face. Without access, the pipeline falls back to its own diarizer: ECAPA embeddings on 1.5 s windows with a 0.75 s hop, agglomerative clustering, then smoothing. The run below used the fallback. Both backends output the same structure, and `_meta.json` records which one ran.
3. **Intersect them.** A segment is VAD speech ∩ one speaker's *exclusive* turn. Regions where two speakers overlap are measured. If more than 10% of a candidate segment is overlapped, the segment is rejected as `overlapped_speech`, because a single transcript cannot be correct for two simultaneous talkers. *Caveat for this run:* overlap comes from the diarizer, and the ECAPA fallback gives each window exactly one speaker, so it cannot see overlap. A second diarizer that can, NVIDIA Streaming Sortformer, now re-checks every mono segment (item 6).
4. **Merge and split.**
   - Pieces from the same speaker separated by less than 0.8 s are merged up to 30 s.
   - Anything longer is split at the deepest pause or, if there is none, at the quietest 200 ms of energy.
   - Each segment gets 150 ms of padding, clamped so it never crosses into another speaker's turn.
   - Segments under 1 s are rejected as `too_short`. LID and the agreement checks are unreliable below that. They are not discarded unheard, though: the filler stage gives each one a quick IndicConformer decode in the speaker's own language, and the 94 that are "haan", "accha", "hmm"… are kept in `fillers/`.
5. **Link speakers across recordings.** Each local speaker gets an ECAPA embedding from up to 30 s of their speech. The embeddings are clustered (cosine distance 0.35) into a global `speaker_global` ID. That ID drives the speaker-disjoint train/dev/test split, and it shows when the same person appears in several recordings.
6. **Who is speaking, measured, and a second opinion.** There is no human diarization of this data, but the 5 stereo calls carry their own: each speaker is on their own channel. [`experiments/diarization_bench.py`](experiments/diarization_bench.py) mixes them to mono, runs every diarizer on the mix and scores it against the channels. The calls are easy (two of them have 1 and 6 speaker changes in 15 minutes), so it also builds a **fast-turn stress test** from the same voices: each speaker's speech cut into 1.5–6 s turns and interleaved, with some overlap, about 20 changes a minute, busier than the busiest mono call (14 a minute). Confusion is speech given to the wrong speaker; DER adds missed speech and false alarms (10 ms frames, no collar):

   | diarizer | DER natural | confusion natural | DER fast | confusion fast | speakers found (true 2) | real-time factor |
   |---|---:|---:|---:|---:|---|---:|
   | ECAPA clustering, 1.5 s windows (**this run**) | 2.6% | 0.8% | 14.2% | 8.4% | 3,2,2,2,2 | 0.03 |
   | ECAPA, 1.0 s windows, 0.25 s hop, 2 speakers | 2.6% | 0.8% | 9.3% | 3.5% | 2 everywhere | 0.06 |
   | NVIDIA Streaming Sortformer v2.1, offline (30 s chunks) | 8.8% | 0.2% | 7.5% | 0.8% | 2,2,3,3,4 | 0.01 |
   | NVIDIA Streaming Sortformer v2.1, **live** (1.04 s latency) | 9.1% | 0.9% | 7.2% | 0.6% | 2,2,4,3,4 | 0.18 |
   | **Hybrid: Sortformer (live) decides who, Silero VAD decides when, tiny speakers folded** | **2.6%** | **0.2%** | **6.4%** | **0.7%** | 2 everywhere | 0.18 |

   Sortformer is an end-to-end neural diarizer: it predicts every speaker's activity per 80 ms frame, so it sees overlap, and an arrival-ordered speaker cache keeps labels stable while it streams. Alone it misses speech (its own voice detector is conservative) and sometimes invents a short-lived third or fourth speaker; giving the *when* to Silero and folding speakers that hold under 5% of a call fixes both. What remains (about 2.4% natural, 5.7% fast) is the VAD boundary, which every system here shares. Iterations that did not help: 0.75 s ECAPA windows (embeddings too noisy), re-labelling turn edges with 1 s windows at 0.1 s steps (small gain, 4× slower), dropping VAD speech Sortformer does not confirm. pyannote *community-1* was stopped after 3 of the 5 calls: at about 0.9× real time on this Mac's CPU (its LSTM fails on the Apple GPU) it was the slowest, and on those 3 calls it was also the least accurate: DER 7.8% natural and 15.7% fast, against 2.6% and 6.5% for the hybrid, and it heard only one speaker in one fast call. Every other configuration tried, on all 5 calls: [`experiments/diarization/results.md`](experiments/diarization/results.md).

   **Used now, without re-cutting the corpus:** Sortformer (offline setting) runs on every mono call ([`tools/diarize_sortformer.py`](tools/diarize_sortformer.py), in its own NeMo environment because NeMo 3.0 needs PyTorch ≤ 2.14) and `validate` checks each segment ([`asrcurate/speakercheck.py`](asrcurate/speakercheck.py)). Over 30% of the segment from another speaker → review, `speaker_mixed` (it spans a turn change). Over 30% overlap → review, `overlap_detected`; 10–30% → `overlap` in `flags`, metadata only. The thresholds follow the measurement: Sortformer's overlap frames are 84–87% right on busy conversation but only 45% on the calm calls, and a transcript four ASR models agree on has survived light overlap. Result: it agrees with the segment's speaker on 1,471 of 1,529 mono segments; 38 span a turn change, 55 overlap heavily, 115 overlap lightly. **Next run:** switching segmentation itself to the hybrid needs every mono segment decoded again by all five models (about 4 hours on this Mac), so it is the first change for the next full run, not this one. The clip explorer shows the live model's output as its own lane, with a readout that lags playback by 1.04 s, exactly what a live system would display.

Short clips (under 60 s) are already single utterances. They are only trimmed to speech.

### Q2. How do you assign the correct language, especially for short utterances?

Short utterances are where language ID breaks. On this corpus, a probe with Whisper's own LID labelled Kannada as Tamil or Gujarati, Gujarati as Hindi, and several clips as Korean, Japanese or Portuguese. Four layers fix that:

1. **Restrict the label space** to the plausible set: the 22 scheduled Indian languages plus English, configurable. Each model's posterior is renormalized over that set. Most short-clip errors are confusions with languages that cannot occur in this corpus.
2. **Two independent acoustic models, fused.** MMS-LID-256 (Meta, wav2vec2-1B) and VoxLingua107-ECAPA (SpeechBrain) are trained on different data with different architectures. Their log-probabilities are combined (weights 1.0 / 0.6). When they disagree, the segment is flagged.
3. **Speaker prior.** Within a recording, each speaker's longer segments (≥ 3 s) give a duration-weighted language posterior. That posterior is a prior for the speaker's short turns. A 1.4 s "haan haan" inherits its speaker's language unless its own evidence is strong.
4. **Text-aware resolution in the ASR stage.** For segments whose LID is not unanimous, MMS-1B-all decodes the audio with *each* candidate language's adapter. The adapter of the spoken language decodes with clearly higher per-frame confidence, which gives a third vote that looks at the phonetics and the words. A label changes only if that vote wins by a margin **and** one acoustic model agrees, so two of three votes are needed.

5. **A transcript model's own language vote.** Indic-Transcribe identifies the language from its encoder before decoding (`lid_top` is kept per segment). When it is confident (≥ 0.9) that the language is a different one, the segment goes to review (`lid_checker_disagrees`). Hindi and Urdu, and Hindi and the Hindi-belt dialect classes it knows, count as agreeing: they are one spoken language with different labels, and its documented weak spot.

After transcription, the **script check** closes the loop. A Kannada label with a transcript in Tamil script, or a verifier model that writes another script, triggers a review or a rejection.

6. **The recording's own language.** Every one of the 71 recordings here turned out to be monolingual (no second language above 5% of its clean speech), so the recording is the strongest evidence for a disputed short segment. A recording gets a language once it has ≥ 30 s of *clean* segments (all language-ID models agree at ≥ 0.95, ≥ 2 s) and ≥ 90% of them agree. A segment whose only problem is its language is then either **confirmed** (its label is the recording's, Indic-Transcribe's language ID agrees at ≥ 0.9, and the independent models agree on the text: flag `lid_rescued_by_recording`, scored as usual) or marked a **relabel candidate** (label differs, and Indic-Transcribe hears the recording's language: `lang_suggested` is stored, and it stays in review, because its transcripts were written in the wrong language). On this data 56 segments were confirmed (55 moved review → accepted) and 60 were caught as mislabelled, mostly Tamil heard as Telugu. Replayed on the accepted set, the rule never overrode a label the models had agreed on. Code-switched recordings are its known blind spot, so the evidence thresholds are configurable (`validate.lang_rescue`). A character n-gram language profile built from the text was also tried and added nothing: the transcripts are already in the assigned language's script, so it only catches garbage the script check already rejects.

Stored per segment: `lang`, `lang_conf`, `lang_margin`, `lang_top3`, each model's vote (`lang_by_model`), `lang_acoustic` vs `lang_prior`, and flags such as `lid_from_prior` and `lid_relabelled_X_to_Y`.

### Q3. How do you generate transcripts?

**One specialist per language writes the transcript; the rest of the panel checks it.** Every segment is transcribed by every model that can actually hear its language (`asr.models`); a model is never asked for a language it does not support, because its output would be noise in another script, not evidence. But the models have different jobs.

**The writers: chosen per language, from evidence.**

| language | writes the transcript | why |
|---|---|---|
| Kannada, Gujarati, Tamil, Bengali, Hindi and the other scheduled Indian languages | **IndicConformer-600M** (AI4Bharat, Conformer-RNNT, MIT) | Closest to the rest of the panel in every major language and the best acoustic (CTC) support; trained on Indian conversational speech; writes numbers as words |
| English | **Qwen3-ASR-1.7B** (Apache-2.0), then Whisper large-v3 | Lowest English error on FLEURS (2.1% WER vs Whisper's 3.9%); IndicConformer has no English |
| any language where the writer fails | the next sane model in `asr.primary` | the segment is then capped at *review* |

**The checkers: independent architectures, independent errors.**

| model | architecture and training | checks | why it is on the panel |
|---|---|---|---|
| **MMS-1B-all** (Meta) | wav2vec2 CTC, one adapter per language, mostly read speech | every language | Also the **acoustic referee**: every hypothesis is scored by CTC forced alignment under its posteriors; and a third language vote (Q2) |
| **Whisper large-v3** (OpenAI) | attention encoder-decoder, 680k h of web audio | English always; Indian languages only on segments the cheap tier cannot settle (§5) | A completely different family; catches the writer's systematic errors. A poor writer of Indian languages (51–106% WER on FLEURS) but a useful independent check |
| **Indic-Transcribe-core** (Bodhan AI / AI4Bharat) | Canary: FastConformer encoder + Transformer decoder, 1.2B | the 22 scheduled languages and English | The most accurate model benchmarked: lowest word error in all 8 languages on FLEURS (Q4), 0.5–3.6 points better than IndicConformer. As IndicConformer's family (see below) it never confirms IndicConformer's text, but it does confirm or contradict every other model's. It also identifies the language from its own encoder, a fourth language vote |
| **Qwen3-ASR-1.7B** (Alibaba) | audio encoder + LLM decoder | Hindi, escalated segments only (and writes English) | On 12 of 12 clips in other Indian languages it wrote Devanagari or romanised text ([evaluation](experiments/qwen3_asr_eval.json)), so it checks only what it can hear |

Four architecture families (CTC, transducer, attention encoder-decoder, LLM decoder) trained on different data make largely independent errors; that independence is what turns their agreement into evidence.

**Why Indic-Transcribe checks but never writes, even where it is as good as the writer.** Its licence (Indic Open Model License v1.0) counts any model "trained substantially on Output of the Software" as a Derivative, and hosting a Derivative for third parties needs Bodhan AI's written approval (or an open release of that model). A corpus built to train a commercially hosted ASR model must therefore not carry its text. Used as a checker, its output only decides *which* segments are kept; the exported transcripts are IndicConformer's (MIT), Whisper's (Apache-2.0) or, as a fallback, MMS's (see the licence table in §6). `asr.checker_only` enforces this in code, and a test pins it.

**Choosing the transcript: consensus among the writers, preference on ties.** With three or more sane hypotheses (not looping, not in the wrong script), the transcript is the *writer* hypothesis that the most other models — checkers included — agree with (phonetic-key CER ≤ 0.25). Ties go to the language's specialist, then to the lowest total CER. A plain medoid is not used: with one broken model it picks between the two good ones by their distance to the broken one. In practice the specialist writes 1,466 of the 1,546 accepted segments (95%, 4.28 of 4.47 h); the exceptions are segments where the other models agree with each other against it, which is exactly when it is likely wrong.

**Which model is the specialist is measured, not assumed.** The report's panel leaderboard scores every model per language without ground truth: its median CER to the rest of the panel, the MMS CTC support of its words, and how often it is chosen. That proxy has a known blind spot, and the benchmark exposed it: in Kannada and Gujarati MMS sits *closest* to the rest of the panel (it is the median-like model, its errors are small and spread out), yet on FLEURS its word error is twice IndicConformer's. So the order of preference is set by measured WER on FLEURS (Q4), and the proxy is kept as a per-corpus sanity check; the human audit (Q4) adds real in-domain CER per model.

**Each model runs where it is fastest.** Segments are at most 30 s, so each is one decoding window (IndicConformer's long-segment guard, above, re-decodes clipped segments in pieces). Whisper is batched straight into CTranslate2, sorted by length; MMS is grouped by language so each adapter loads once. IndicConformer's RNNT decoder makes one small ONNX call per token, which is about 1× real time on a T4 but 30× real time on a 10-core CPU. So `tools/prefill_model.py` decodes any model on any machine into a **per-model hypothesis cache**, keyed by segment, language and model signature (name, pinned revision, decoding settings). The ASR stage only decodes what the cache lacks, so adding a model to the panel never re-runs the others. In the final run: Whisper on a T4 (42 min), MMS on the T4 (18 min including language resolution and scoring), IndicConformer on the Mac CPU (4.91 h in 10 min), Qwen3-ASR on the T4 (0.97 h in 7.5 min), Indic-Transcribe on the Mac GPU (4.91 h in 45 min, 6.5× real time).

### Q4. How do you determine whether a generated transcript is accurate enough?

There is no ground truth, so accuracy is estimated from several **independent** signals. Following uDistil-Whisper, agreement with an independent model predicts true WER better than a model's own confidence does. Each signal is scaled so that 0 means neutral:

| signal | measures | catches |
|---|---|---|
| `agreement`: **phonetic-key CER** between the chosen text and the closest independent model, with `agreement_chance_p`, its quantile in a per-language null distribution of mismatched pairs | whether two different systems heard the same words, regardless of spelling or script | most errors of any model |
| `jury_votes` / `jury_size`: how many of the other panel models match the chosen text within the accept threshold | how broad the agreement is | a transcript only one other model supports |
| `ctc_whisper`: MMS CTC forced-alignment log-likelihood per character of **Whisper's** text | whether a second acoustic model supports Whisper's words, frame by frame | hallucinations, loops, wrong-language output |
| `mms_frame_conf`: MMS mean frame posterior | how sure the CTC model is of its own output | mumbled or noisy speech |
| `whisper_avg_logprob`, `no_speech_prob`, `compression_ratio` | Whisper's decoder confidence | low-confidence and looping decodes |
| `lang_conf`, model agreement on language | whether the language is right | wrong-adapter transcripts |
| DNSMOS OVRL, SNR | acoustic difficulty | noisy segments whose text deserves less trust |
| duration < 3 s | short-segment penalty | context-free fragments |

They are combined into a **single logistic score** (`quality_score`, 0–1), not a cascade of if-statements. The prior weights come from published thresholds and from inspecting this corpus. `tools/calibrate.py` refits them on a hand-labelled gold set: label 200 to 300 segments in the audit page, fit, and the accept threshold is chosen for a target precision (default 95%).

**Measured accuracy against human transcripts: a FLEURS benchmark.** The corpus has no references, so the model ranking is also measured on public data that has them: the first 50 test utterances per language of Google's FLEURS (CC-BY-4.0, 400 clips, 83 min), every model decoded exactly as in the pipeline ([script](experiments/fleurs_benchmark.py), [results](experiments/fleurs/results.md)). Word / character error rate after the pipeline's own text normalisation; clips whose reference contains digits are left out, since references write numbers as digits and the models as words (n = 33–44 per language).

| language | n | IndicConformer (writer) | Indic-Transcribe (checker) | MMS-1B-all | Qwen3-ASR | Whisper large-v3 |
|---|---:|---:|---:|---:|---:|---:|
| Hindi | 44 | 9.3 / 2.8 | **8.8 / 2.7** | 17.5 / 4.9 | 12.8 / 4.6 | 26.5 / 9.4 |
| Kannada | 43 | 13.7 / **1.7** | **11.6** / 2.1 | 25.8 / 3.7 | — | 66.5 / 25.6 |
| Gujarati | 33 | 12.1 / 2.6 | **10.9 / 2.2** | 23.7 / 5.6 | — | 65.1 / 41.3 |
| Bengali | 39 | 10.7 / 2.0 | **9.2 / 1.5** | 23.0 / 5.4 | — | 74.9 / 35.3 |
| Tamil | 37 | 26.5 / **9.3** | **22.9** / 9.7 | 41.3 / 12.6 | — | 51.8 / 13.7 |
| Telugu | 40 | 15.4 / 3.7 | **14.2 / 3.5** | 31.5 / 6.3 | — | 106 / 76.0 |
| Marathi | 36 | 14.5 / 3.0 | **14.0 / 3.0** | 28.5 / 6.2 | — | 77.0 / 24.0 |
| English | 40 | — | 3.6 / 1.2 | 10.2 / 3.5 | **2.1 / 0.9** | 3.9 / 1.4 |

WER / CER in %, lower is better; best per language in bold.

What it settles:
- **It sets the order of preference.** IndicConformer's word error is about half of MMS's in every Indian language, and Whisper is unusable for Indian-language text (51–106% WER). So IndicConformer writes, MMS is the fallback, and Whisper's Indian-language text is never accepted unless others confirm it. In English, Qwen3-ASR beats Whisper (2.1% vs 3.9%), so Qwen writes English (`asr.primary`).
- **Qwen3-ASR is a strong Hindi checker** (12.8%, second only to the two AI4Bharat-lineage models) and, unlike them, comes from a different family, which is why its agreement counts.
- **Indic-Transcribe is the most accurate model in every language**, by 0.5–3.6 WER points over IndicConformer: the strongest available checker, kept out of the exported text for licence reasons (Q3).
- **Tamil is hard for every model** (23–27% WER for the two best, even on read speech), so Tamil's accepted share deserves the closest audit.
- Caveats: FLEURS is read, studio-quality speech, so these are best-case figures; phone conversations will be worse. Whisper here is greedy (Apple MLX); the pipeline runs it with beam 5, which loops less. MMS-1B-all saw FLEURS in its fine-tuning data, so its figures, if anything, flatter it. 50 utterances per language bounds each number to a few points.

**Does agreement predict accuracy? Measured.** A benchmark scores models, not the accept rule. So the rule's own signal was calibrated against human references ([script](experiments/calibration.py), [results](experiments/calibration/results.md)). Clean FLEURS is too easy (90% of clips agree within 10% CER, against a median of 17% for our accepted calls), so every clip was also mixed with real background noise cut from the gaps between speech in these recordings, at 10, 5 and 0 dB SNR: 1,088 points, decoded by IndicConformer and MMS exactly as tier 1 runs them. Findings:
- **Native-script CER predicts error; the phonetic key alone is too coarse to.** Spearman ρ = 0.36 between writer-vs-checker CER and the writer's true WER (0.28–0.47 per language, except Bengali at 0.02), against 0.20 for the phonetic key, which drops vowels and so scores 90% of pairs under 0.10; on its own at 0.25 it would keep 98% of these clips and filter almost nothing.
- **The curve is monotone and steep where it matters:** 11.5% WER (95% CI 10.5–12.5) for clips agreeing within 0.05, 16.0% at 0.05–0.10, 19.5% at 0.10–0.15, 22–25% at 0.15–0.30, 54% at 0.30–0.50, 72% above.
- **So the phonetic key stays as the accept test** (it is robust to the spelling variation that is real on calls; see "Why a phonetic key" below), **and native-script CER grades the accepted set** into gold / silver / bronze (`decide.tiers`), each with an expected WER from an isotonic fit of this curve. Estimates: gold ~15%, silver ~23%, bronze ~47%, whole accepted set ~24%; Tamil ~29%, Hindi ~22%.
- Caveats: read speech, even with call noise, lacks overlap, disfluency and code-mixing; MMS was fine-tuned on FLEURS training data, so it agrees with the writer more readily here; 39% of accepted calls have CER above 0.20, where the calibration has only 41 points. Mixing noise in moved the clips less than real calls do (median CER 0.05 even at 0 dB), which says the spread on calls comes mostly from how people talk, not from noise.

**Measuring real accuracy: a blind human audit.** Everything above is model evidence. The one number that is not is what a person hears. `tools/review_page.py --mode audit --minutes 30` draws a stratified random sample sized to a listening budget (70% accepted, since the precision of *accepted* is the key number, and 15% each of review and rejected, to check the thresholds). The page hides the pipeline's verdict and the source model, so the listener is not anchored. For each clip they mark *correct / minor errors / wrong / wrong language / not speech / can't judge*, all on the keyboard, and can fix the transcript in place. `--langs hi,kn` restricts the sample to the languages the listener understands. `tools/audit_score.py` then reports:
- the precision of *accepted* with a Wilson 95% interval, overall and per language, reweighted to the corpus language mix;
- the human-measured CER of the exported transcripts;
- a **ground-truth CER per model and language**, from the corrected clips, which replaces the agreement-based leaderboard;
- how the review and rejected bands actually fared.

A first blind audit of 32 clips was done. Of the 17 accepted clips audited, 15 were usable (88%, Wilson 95% interval 66 to 97%); the two failures were Hindi clips labelled Marathi. The 17 were 14 Hindi and 3 labelled Marathi, so no Kannada, Bengali, Gujarati or Tamil has been checked by a person yet. With only 17 accepted clips the interval is wide, so it is a first measurement, not a certificate.

**Accepted** needs all of: score ≥ 0.75, *no* review triggers, phonetic agreement ≤ 0.25, and agreement beyond chance (`agreement_chance_p ≤ 0.01`, which stops two models agreeing on a one-word "yes" from counting as verification). These are deliberately strict: with thousands of hours, a dropped segment costs almost nothing and a wrong label costs a lot.

**Why a phonetic key.** Two models that heard the same words still disagree in spelling (vowel length, gemination, aspiration), word splits and script (English words in Latin script versus transliterated). Native-script CER counts all of that as error. On this corpus, pairs where both models are plainly right scored 0.2–0.4. The key romanizes every script (ISO 15919), then drops vowels, aspiration and diacritics, merges voiced/unvoiced pairs and collapses doubled letters: `ಕೇವಲ ಒಂದು ಎಲೆಕ್ಟ್ರಾನಿಕ್` and `ಕೇವಳ ಒಂದು ಎಲೆಕ್ಟರಾನಿಕ` both become `kvlntlktrnk`. To check that this doesn't create false agreement, each segment's transcript is compared with the closest of the verifier texts of a *different* random segment, just as `agreement` takes the closest of its own verifiers. That null distribution has its 1st percentile at 0.58–0.63 in every major language, so the 0.25 accept threshold sits far below chance. Native-script CER (`agreement_cer`) is kept too: the calibration above shows it tracks true error better than the phonetic key, so it sets each accepted segment's tier.

### Q5. How do you detect incorrect, incomplete or hallucinated transcripts?

Named checks. Each one either **rejects** outright (a veto) or **sends to review**:

| failure mode | check | action |
|---|---|---|
| Whisper repetition loop | zlib compression ratio > 2.4; unique-word ratio ≤ 0.4; any trigram repeated > 4 times | reject |
| Gibberish | a word > 40 characters, or a character repeated ≥ 6 times | reject |
| Text with no audio under it | Whisper `no_speech_prob` > 0.6 and logprob < −1 | reject |
| Stock hallucination ("thank you for watching", "subscribe", …) | phrase list (configurable), applied **only when the other model does not hear it too**, because "thank you" can be real speech | reject |
| Wrong language or script | > 10% of letters outside the language's script | reject |
| Text the acoustic model cannot read | > 30% of characters out of the CTC vocabulary | reject |
| Incomplete transcript (dropped words) or padding (invented words) | characters per second outside [3, 25] → reject. Robust per-language z-score > 3.5 → review. Missing or extra words also raise the agreement CER and lower the CTC score. | reject / review |
| Primary model failed its own checks | the fallback model's text is used | review |
| Code-mixing | > 30% Latin letters inside an Indic transcript | review (legitimate in Indian conversations, but needs a convention) |
| Only one model produced text | no cross-check possible | review |
| The **verifier** failed: Whisper hit its 448-token limit mid-character, or looped | truncated or loop-trimmed text is compared with the matching prefix of the transcript (`verified_fraction`). If nothing usable remains, there is no evidence either way. Never reject on that alone. | review |
| Numbers written as digits | training text must be spoken form, and "1610" cannot be compared with its spoken words | review (`digits_need_verbalization`) |
| Writer dropped the opening (or closing) words | ≥ 2 checkers, one outside the writer's family, hear ≥ 6 characters (≥ 0.6 s) before its first word; re-decoded in ≤ 8 s pieces, kept only if the gap closes | repaired, else review (`writer_edge_truncated`) |

### Q6. How do you handle disagreement between validation signals?

Disagreement is resolved by an explicit order of precedence, not ad hoc:

1. **Vetoes beat scores.** A hard failure (no speech, overlapped speech, distorted audio, wrong script, a repetition loop, …) rejects the segment whatever its confidence. A confident hallucination is still a hallucination.
2. **Soft signals are weighed, not voted.** They are combined in one logistic score, so strong agreement can outweigh a mediocre DNSMOS, and a low CTC score can sink a confident Whisper decode. The weights can be learned from labels.
3. **Specific disagreements become review triggers.** Some disagreements carry information a score would blur:
   - the two LID models disagree (and CTC resolution did not settle it);
   - the CTC language vote conflicts with the label;
   - the verifier model writes in another script;
   - the primary model failed its checks;
   - the speaking rate is an outlier.

   These cap a segment at **review**. They never reject it on their own, and they never let it through unseen.
4. **Language disagreement is resolved by a third, independent vote**: the MMS adapter re-scoring described in Q2. Two out of three votes are required to relabel.
5. **Model disagreement is resolved by consensus, not by a fixed hierarchy.** The transcript is the hypothesis most other panel models agree with. Only a tie falls back to the language's preferred model, and that preference is itself measured (the panel leaderboard). A broken model, such as a looping Whisper, is not a voter at all, so it can neither choose the transcript nor veto it.
6. **The review queue is sorted by informativeness.** Segments closest to the accept threshold come first: the labels most likely to change the decision and most useful for recalibrating it.
7. **A person has the last word, and the machine's view is kept.** Decisions saved from the review pages (approve, approve with an edited transcript or another language, wrong, not speech) go into `data/human_labels/`, and `tools/apply_labels.py` re-runs decide → export with them: approved becomes accepted with the person's text and language, wrong becomes rejected. Each such segment keeps `machine_status` and `machine_reasons` next to `human_verdict`, so the audit trail shows both, and the same labels feed `tools/calibrate.py`. For clips whose language is in doubt (most often Hindi vs Urdu: one spoken language, two scripts), the clip explorer offers IndicConformer's transcript in each likely language, so the reviewer picks a script instead of retyping it.

### Q7. What metadata do you store per segment?

Each row of `manifest.parquet` / `all_segments.parquet` (every segment, rejected ones included, with reasons) holds:

- **Identity and provenance:** `segment_id` (`{source}__{start_ms}-{end_ms}`), `source_file`, `source_id`, the original file's sha1, `channel`, `start`/`end` in the source, `kind` (conversation or clip), `pipeline_version`, `config_hash`.
- **Audio:** `duration`, `sample_rate` (16 kHz, plus `orig_sr`, `orig_channels`), `speech_ratio`, `overlap_ratio`, `noise_dbfs`, `rms_dbfs`, `clip_ratio`.
- **Quality:** `dnsmos_sig`, `dnsmos_bak`, `dnsmos_ovrl`, `snr_db`, `quality_tier` (clean / moderate / noisy).
- **Speaker:** `speaker_local` (within the recording), `speaker_global` (linked across recordings), diarization backend.
- **Language:** `lang`, `lang_conf`, `lang_margin`, `lang_top3`, `lang_by_model`, `lang_acoustic`, `lang_prior`, CTC language scores, and `lid_checker` (Indic-Transcribe's own guess and its probability).
- **Transcript:** `text`, `text_normalized`, `text_source` (which model), `text_selection` (consensus / primary / fallback), `asr_panel` (the models that voted), `asr_tier` (1 = settled by the cheap tier, 2 = escalated to the slow checkers), and every model's hypothesis (`hyp_texts`).
- **Validation features:** `agreement` (phonetic), `agreement_chance_p`, `jury_votes`, `jury_size`, `verified_fraction`, `verifier_state`, `phonetic_cer`, `agreement_cer` (native script), `cross_cer`, `ctc_score`, `ctc_whisper`, `ctc_oov`, `mms_frame_conf`, Whisper logprob / no-speech / compression, `chars_per_sec`, script profile, repetition stats.
- **Content type:** `content_type` (speech / filler / backchannel), `filler_type`, `filler_evidence` (verified / two_models / quick_decode), `quick_text` for clips only the quick pass heard, and for set-aside segments `status_before_filler` / `reasons_before_filler`.
- **Speaker check (mono calls):** `sortformer_speaker`, `sortformer_agrees` (with the segment's ECAPA speaker), `speaker_other_share`, `speaker_overlap_share`.
- **Decision:** `status` (accepted / review / filler / rejected), `tier` (gold / silver / bronze / human, accepted only), `decision_reasons`, `quality_score`, `review_priority`, `split`, `dup_group` / `dup_count` (clips saying the same sentence), `flags`, and for segments a person decided, `human_verified`, `human_verdict`, `machine_status`, `machine_reasons`.

---

## 3. Outputs

```
data/output/
  audio/<lang>/<segment_id>.flac      accepted segments, 16 kHz mono 16-bit FLAC
  manifest.jsonl, manifest.parquet    one row per accepted segment, all metadata
  all_segments.parquet                every segment, including rejected ones, with reasons
  nemo/{train,dev,test}.jsonl         NeMo / Lhotse manifests, all languages (multilingual training)
  languages/<lang>/                   the same dataset separated by language (one model per language):
      {train,dev,test}.jsonl            NeMo / Lhotse manifests for that language only
      metadata.parquet                  full per-segment metadata for that language
  languages/summary.{csv,json}        per language: segments, hours, split minutes, speakers,
                                      which model wrote its transcripts and which checked them
  fillers/manifest.jsonl, fillers/audio/<lang>/   fillers and backchannels, kept apart, with type and evidence
  review/queue.csv + review/*.flac    human-review queue, most informative first
  rejected.jsonl                      segment id, duration, reasons
  report/report.md (+ figures)        funnel, hours by language, reasons, distributions
  report/pipeline.html                interactive pipeline map with a language selector (+ pipeline_routing.png)
  index.html                          links every page
  review/queue.html, review/audit.html  listening pages for review and blind audits (audio embedded)
```

Splits are speaker-disjoint within each language, and every NeMo manifest line carries the segment's `tier`, so a trainer can keep gold + silver with one filter. Clips saying the same sentence (same spelling-insensitive phonetic key, at least 4 words: e.g. a scripted greeting) share a `dup_group`; a copy that would put one sentence in both train and dev/test is held out of evaluation (`split = held_out`), so test scores cannot be inflated by memorised text. On this sample no sentence repeats (one near-repeat, two speakers in one Gujarati call, both in train); at call-centre scale scripted lines repeat thousands of times, and the check is a linear hash join. Digits never reach the accepted set: a transcript with digits goes to review, because training text must be in spoken form and the agreement test cannot compare "1610" with its words (0 of 1,546 accepted contain one). Every `audio_filepath` is relative to `data/output/`.

## 4. Running it

```bash
uv venv && uv pip install -e ".[apple,dev]"        # or .[cuda] on an NVIDIA machine
python -m asrcurate run --stages ingest:quality --set diarization.backend=ecapa   # CPU stages (as run here)
python tools/prefill_model.py --model indicconformer --from data/work/asr/manifest.jsonl   # optional: decode one panel model ahead, on any machine
python -m asrcurate run --stages lid,asr            # GPU stages (or notebooks/colab_gpu_stages.ipynb)
python -m asrcurate run --stages validate:export
python -m asrcurate.report
python tools/review_page.py --mode audit --minutes 30   # blind audit page (add --langs hi,kn for languages you know)
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-nemo/bin/python tools/diarize_sortformer.py --device mps   # second-opinion diarization (own env: uv venv .venv-nemo && uv pip install 'nemo_toolkit[asr]' 'torch~=2.14.0')
python experiments/diarization_bench.py prepare && python experiments/diarization_bench.py run --systems ecapa && python experiments/diarization_bench.py score   # diarization benchmark
python tools/clip_explorer.py --recording audio_033 --start 770 --minutes 6   # one recording, every decision: plays it with each clip marked and explained, and lets you correct it
python tools/apply_labels.py ~/Downloads/labels_explorer_audio_033.json      # put your decisions into the dataset (decide -> export, then the report)
python tools/audit_score.py --labels ~/Downloads/labels_audit.json   # real precision, CER, per-model leaderboard
python experiments/fleurs_benchmark.py decode --model indicconformer --set asr.indicconformer.decoding=ctc --tag ctc   # RNNT vs CTC
python experiments/model_ablation.py   # what each model buys: leave-one-out + escalation, priced in decode time
python experiments/calibration.py decode && python experiments/calibration.py analyse   # agreement vs true WER, tier estimates (~20 min)
python experiments/fusion.py           # can combining models beat the writer? (FLEURS)
python experiments/telephony.py        # how much a phone line alone costs the writer
pytest -q                              # 40 tests, incl. tests/test_faults.py: corrupt, empty, NaN, m4a and clashing-name inputs
```

Any config value can be overridden: `--set validate.agreement.accept_cer=0.2 asr.batch_size=8`. The run reported here used `diarization.backend=ecapa`.

**Gated models.** IndicConformer needs its Hugging Face terms accepted. Its weights are loaded from `models/indic-conformer-600m-multilingual` when that folder exists (`asr.indicconformer.local_dir`), otherwise downloaded at the pinned revision. A GPU box therefore needs the weights, never the token.

## 5. Scaling to thousands of hours

- **Escalation: the slow checkers run only where the cheap tier is unsure (built in, `asr.escalation`).** Tier 1 runs on every segment: IndicConformer (the writer), MMS (the acoustic referee) and Indic-Transcribe, whose language check has to see everything. Validate and decide then run on a copy of the rows. A segment tier 1 accepts **with a margin** (score ≥ accept + 0.15) **and that is at least 2 s long** is settled. Everything else, **639 segments / 0.72 h** here, also gets Whisper and, for Hindi, Qwen3-ASR, which are the two slowest models (2.1× and 1.2× real time on an M4, against 22× for IndicConformer). English keeps its full panel. Measured against the full panel ([ablation](experiments/ablation/results.md)), it took three iterations:

  | tier 1 | rule for settling a segment | decode time | decisions different from the full panel |
  |---|---|---:|---|
  | (full panel on everything) | — | 275 min | — |
  | writer + MMS | any accept | 78 min (−72%) | 16 segments: 7 language mismatches slipped through, because Indic-Transcribe's language check never ran |
  | writer + MMS + Indic-Transcribe | any accept | 107 min (−61%) | 10 segments (28 s): borderline accepts the slow checkers would have queued |
  | writer + MMS + Indic-Transcribe | margin 0.05, ≥ 2 s | 108 min (−60%) | 2 segments (5 s) |
  | **writer + MMS + Indic-Transcribe** | **margin 0.15, ≥ 2 s (shipped)** | **110 min (−60%)** | **none** |

  The margin was chosen on this same corpus, so on new data expect a handful of segments to differ. The audit sample is the check: every audited segment carries its `asr_tier`. An earlier version of this idea ([cascade analysis](experiments/cascade_analysis.md)) gated on CTC support alone and saved 45%, but 1.5% of what it skipped would have been decided differently. Gating on the pipeline's own decision is both cheaper and exact.

  Confirmed on the real run, not only in simulation: the escalated pipeline decided all 2,266 segments exactly as the full panel did, Whisper and Qwen ran on 639 segments (0.72 h), and the ASR decode time fell from 275 to 110 min. **The trade-off:** a clear segment now records one independent confirmation instead of two or three, so a downstream user who wants a "triple-verified" subset gets a smaller one (102 segments instead of 989). Without Whisper's vote, consensus picks IndicConformer over MMS on 24 accepted segments (and the reverse on 1); IndicConformer has about half MMS's WER on FLEURS. `asr.escalation.enabled=false` restores the full panel; Whisper and Qwen come back from their hypothesis cache, so only MMS runs again.
- **Per-model caching.** ASR hypotheses are cached per model, keyed by segment, language and model signature. Models can be added to the panel, re-run or decoded on different machines (GPU for Whisper/Qwen/MMS, CPU for IndicConformer) without re-decoding anything that has not changed.
- **Sharding.** Every stage is a pure function of the previous manifest and the config, and works per recording. For a large corpus, shard the input list and run the same CLI per shard: one process per GPU, or one Slurm/K8s array task per shard. Manifests concatenate. The per-segment DNSMOS cache shows the pattern: re-running a stage after a change only computes new work.
- **Throughput (measured on this run).** Ingest took 17 s; segmentation 8 min (Mac, ECAPA on MPS); DNSMOS quality 9.5 min on the CPU (6 s when cached); LID 3.5 min on a T4; validate → export under 15 s. ASR, per model, on 4.9 h of speech: Whisper large-v3 42 min (T4), MMS-1B-all 18 min including language resolution and CTC scoring (T4), IndicConformer 10 min (10-core CPU), Qwen3-ASR 7.5 min for its 0.97 h of Hindi and English (T4). Whisper's beam search dominates. Known speed-ups, in order of payoff:
  1. Cap Whisper's output length by segment duration. Beam search over Indian-language scripts emits many byte-level tokens, and one looping hypothesis holds its whole batch until `max_length`.
  2. Run MMS in fp16 with length-bucketed batches. This run decoded MMS one segment at a time in fp32.
  3. Use A100/L4-class GPUs, about 4–8× a T4.
  4. Use Whisper large-v3-turbo as the verifier, about 3× faster with slightly weaker agreement evidence.

  The pipeline only needs the GPU stages to scale. Everything else is CPU work that parallelizes across recordings.
- **Storage and I/O.** Audio is decoded once to 16 kHz FLAC (about 3× smaller than the WAVs). Segments are read by seeking, not by cutting files. Work happens on local disk, not network mounts: on Colab, reading from the Drive mount was I/O-bound at 5% CPU, and copying to local SSD fixed it.
- **Interop.** The NeMo / Lhotse manifests feed NeMo Curator, Lhotse and ESPnet directly. Parquet metadata goes straight into DuckDB or Spark for slicing.
- **Reproducibility.** Every stage's cache key combines `PIPELINE_VERSION`, the hash of the config sections it reads, the hash of its input manifest and the hash of its own source code. Add pinned model revisions, seeded splits and the raw file's sha1 on every row, and any exported segment can be traced to the exact audio, code and configuration that produced it.

## 6. Design decisions on this data, and limitations

**Model licences.** A dataset pipeline is only as usable as the licences of the models inside it, so each one was checked:

| model | role here | licence | consequence for a commercial production run |
|---|---|---|---|
| IndicConformer-600M | writer (Indian languages) | MIT | none |
| Whisper large-v3 | writer (English), checker | Apache-2.0 | none |
| Qwen3-ASR-1.7B | checker (Hindi, English) | Apache-2.0 | none |
| VoxLingua107 ECAPA | language ID vote | Apache-2.0 | none |
| Indic-Transcribe-core | checker, language vote | Indic Open Model License | a model trained substantially on its *output* is a Derivative, and hosting one for third parties needs Bodhan AI's approval: so it never writes (Q3) |
| MMS-1B-all, MMS-LID-256 | checker, acoustic referee (CTC scoring), language vote | CC-BY-NC-4.0 | **non-commercial use only.** This evaluation run is fine; a production run at a company needs a licence from Meta or a replacement. IndicConformer is a hybrid CTC/RNNT model, so its CTC head can take over forced-alignment scoring, and the language vote can move to VoxLingua (Apache-2.0) plus Indic-Transcribe's own language ID |


- **Noise is not a defect.** A DNSMOS OVRL ≥ 2.0 veto would have dropped 10% of segments, including half of two noisy recordings whose *speech* scores fine (SIG ≈ 3.0). For a call-centre ASR corpus, noisy but intelligible speech is the valuable data. So only distorted speech is vetoed (SIG < 2.3 or OVRL < 1.5); everything else is tiered and verified harder by the transcript checks.
- **No single model is the reference.** On this corpus Whisper large-v3 is the weakest model in every Indian language (frequent spelling and word-boundary errors, 13% of long outputs truncated at its token limit), MMS-1B-all is faithful but misspells, IndicConformer is the strongest, and Qwen3-ASR matches it on Hindi but cannot do the other Indian languages. A fixed "primary model" would inherit one model's blind spots, so the transcript is chosen by consensus, and the preference used for ties comes from the measured leaderboard.
- **Overlapped speech on mono audio.** It is detected only with pyannote; see Q1. The ECAPA fallback cannot see overlap. Access to pyannote *community-1* is now in place; switching is one flag (`diarization.backend=pyannote`), but it changes every segment boundary and so re-runs every later stage, so it is the first step of the next full run rather than a patch to this one.
- **Gated models.** IndicConformer and pyannote *community-1* need their Hugging Face terms accepted; the pipeline still runs without them (ECAPA diarizer, a smaller ASR panel). Without IndicConformer the writer falls back to MMS; without Indic-Transcribe-core the pipeline loses its fourth language vote and one checker.
- **Tested and dropped: combining models' transcripts.** Word-level voting (ROVER-style) and picking the most-agreed hypothesis (MBR) were both tried on FLEURS with the licence-safe models ([script](experiments/fusion.py), [results](experiments/fusion/results.md)). Both are worse than IndicConformer alone: +0.9 WER points for voting (95% CI +0.5 to +1.3) and +5.9 for MBR selection, and even an oracle that picks the best hypothesis per clip gains only 1.0 point. The checkers are too weak to out-vote the writer, so one specialist writes and the others only check.
- **Tested: phone-line quality alone costs almost nothing.** FLEURS through a simulated phone line (8 kHz, 300–3400 Hz, G.711 μ-law) moved IndicConformer from 13.5% to 13.9% WER ([results](experiments/telephony/results.md)); these recordings are 44.1–48 kHz anyway. What makes calls hard is the speech itself (overlap, disfluency, code-mixing, short turns), which is why the audit and the review queue focus there.
- **Broken inputs were tested on purpose, and the crashes they found are fixed.** 25 deliberately bad files went through the pipeline in an isolated copy: 0-byte, truncated and fake WAVs, m4a, NaN samples, 8 kHz to 96 kHz/24-bit, float WAV, 6-channel, identical stereo channels, silence, noise, music, a 25-minute file, and two files with the same name in different folders. Seven real problems were reproduced and fixed, each with a test in `tests/test_faults.py`: one unreadable file used to crash the whole run (now skipped, logged, and listed in `ingest/rejected.jsonl`); m4a crashed although listed as supported (now decoded through ffmpeg); a 0-frame file crashed the next stage; NaN audio was silently kept; two files with the same name overwrote each other's audio (now disambiguated by path); an edited file of the same size was not re-processed (the cache key now includes the modification time); and one language-ID model failing to load stopped the stage (it now continues with the others and stops only if none load). The quality stage also saves its progress every 200 segments. Re-run on the real input, the fixed ingest produced a byte-identical manifest, so none of this changed the dataset. Not yet fixed: only channel 0 of a 3+ channel file is used, a 0.2 s clip is labelled `no_speech` rather than `too_short`, and DNSMOS scores quiet speech lower because it is not level-normalized.
- **Ground truth is thin.** Most confidence statements here are model-based. The only human measurement is a small blind audit of 32 clips (17 accepted, 15 usable, none in Kannada; Q4); a larger one with `data/output/review/audit.html` would give the accepted set's real error rate and per-model CER, and feed `tools/calibrate.py`, which refits the score weights and picks the accept threshold for a target precision.
- **Code-mixing convention.** MMS and IndicConformer write English words in the native script (`रिस्क`); Whisper and Qwen3-ASR often write them in Latin (`risk`). The phonetic key treats the two as equal, so they agree. The exported text mostly follows IndicConformer, which gives a native-script convention, and segments whose chosen text is more than 30% Latin go to review. Whether the dataset should keep English in Latin script instead is a policy decision for the dataset owner.
- **What is left in review.** The panel cleared the mechanical part of the queue (truncated or looping verifiers, single-model transcripts, most digits). What remains is mostly *language* questions (102 segments, 60 of them caught as mislabelled by the recording-level check, Q2) and the gray band just short of the accept threshold. Those are the segments where a human label is most informative, and the labels feed `tools/calibrate.py`.
