# What each model buys, priced in decode time

Decode time on one Apple M4 (IndicConformer on CPU, the rest on the GPU), from the FLEURS benchmark's measured speed x the audio each model decodes. Decisions from the real validate + decide stages re-run on the full-panel ASR results with models removed. The reference is the full panel's own decision (no human labels).

## Speed (x real time, higher is faster)

| model | x real time |
|---|---:|
| indicconformer_ctc | 28.36 |
| indicconformer_rnnt | 21.62 |
| mms | 9.92 |
| indictranscribe | 7.08 |
| whisper | 2.1 |
| qwen | 1.18 |

## Leave-one-out and cascades (4.91 h of speech through ASR)

| configuration | decode min | saved | accepted h | review h | rejected h | decisions differing from full panel |
|---|---:|---:|---:|---:|---:|---|
| full panel | 275 | 0% | 4.39 | 0.35 | 0.27 | 0 accepted lost (0.00 h), 0 gained |
| no Whisper on Indian languages | 134 | 51% | 4.32 | 0.38 | 0.32 | 67 accepted lost (0.08 h), 10 gained |
| no Indic-Transcribe | 233 | 15% | 4.22 | 0.41 | 0.38 | 43 accepted lost (0.17 h), 13 gained |
| no Whisper (Indian) + no Indic-Transcribe | 93 | 66% | 4.14 | 0.41 | 0.47 | 113 accepted lost (0.26 h), 18 gained |
| writer + MMS only (Indian) | 44 | 84% | 4.08 | 0.45 | 0.48 | 135 accepted lost (0.32 h), 16 gained |
| writer + MMS + Indic-Transcribe (Indian) | 85 | 69% | 4.27 | 0.41 | 0.33 | 84 accepted lost (0.12 h), 10 gained |
| cascade: writer+MMS first (no language check in tier 1) | 78 | 72% | 4.40 | 0.34 | 0.27 | 16 segments (33 s) |
| cascade: writer+MMS+Indic-Transcribe first | 107 | 61% | 4.40 | 0.35 | 0.27 | 10 segments (28 s) |
| cascade: same, settle only clear accepts (margin 0.05, >= 2 s) | 108 | 60% | 4.39 | 0.35 | 0.27 | 2 segments (5 s) |
| cascade: same, margin 0.15, >= 2 s (shipped) | 110 | 60% | 4.39 | 0.35 | 0.27 | 0 segments (0 s) |

## FLEURS: does the agreement gate throw away good transcripts?

On clean read speech the writer (IndicConformer) is verified by MMS on 99.6% of 272 clips (WER 13.8% on those). Adding Whisper or Qwen as checkers changes nothing here: on clean speech one independent checker is enough, so the slow checkers earn their cost only on hard audio - which is what the cascade gives them.

