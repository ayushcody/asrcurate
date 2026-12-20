Speaker diarization on the 5 stereo calls mixed to mono, scored against the channels (10 ms frames, no collar unless stated; lower is better). `fast` interleaves the same voices in 1.5-6 s turns with some overlap. Real-time factor on an Apple M4 (Sortformer on its GPU, the rest on CPU); hybrids reuse Sortformer's and Silero's outputs.

| system | DER natural | confusion natural | DER fast | confusion fast | DER@0.25 s fast | speakers found (true 2) | real-time factor |
|---|---:|---:|---:|---:|---:|---|---:|
| hybrid[sortformer_1s+vad,minshare=0.05] | 2.6% | 0.2% | 6.4% | 0.7% | 0.7% | 2,2,2,2,2 | — |
| hybrid[sortformer_1s+vad,minshare=0.05,strict] | 3.3% | 0.1% | 6.5% | 0.6% | 0.8% | 2,2,2,2,2 | — |
| hybrid[sortformer_1s+vad,reach=0.3] | 3.4% | 0.9% | 6.6% | 0.8% | 0.9% | 2,2,4,3,4 | — |
| hybrid[sortformer_1s+vad,reach=0.5] | 3.4% | 0.9% | 6.6% | 0.8% | 0.9% | 2,2,4,3,4 | — |
| hybrid[sortformer_1s+vad] | 3.4% | 1.0% | 6.6% | 0.8% | 0.9% | 2,2,4,3,4 | — |
| hybrid[sortformer_30s+vad,minshare=0.05] | 2.5% | 0.1% | 6.8% | 0.9% | 1.0% | 2,2,2,2,2 | — |
| hybrid[sortformer_30s+vad,minshare=0.05,strict] | 2.7% | 0.1% | 6.9% | 0.6% | 1.2% | 2,2,2,2,2 | — |
| hybrid[sortformer_30s+vad] | 2.7% | 0.3% | 6.9% | 1.0% | 1.2% | 2,2,3,3,4 | — |
| sortformer_1s | 9.1% | 0.9% | 7.2% | 0.6% | 2.3% | 2,2,4,3,4 | — |
| sortformer_30s | 8.8% | 0.2% | 7.5% | 0.8% | 2.6% | 2,2,3,3,4 | — |
| ecapa[window_sec=1.0,hop_sec=0.25,two=1] | 2.6% | 0.8% | 9.3% | 3.5% | 0.8% | 2,2,2,2,2 | 0.064 |
| ecapa[window_sec=1.0,hop_sec=0.25,resmooth=1.0,minfr=3] | 2.7% | 0.8% | 9.8% | 3.9% | 1.9% | 2,3,2,2,2 | 0.212 |
| ecapa[window_sec=1.0,hop_sec=0.25] | 2.6% | 0.8% | 10.2% | 4.4% | 1.9% | 2,3,2,2,2 | 0.057 |
| ecapa[window_sec=0.75,hop_sec=0.25] | 5.0% | 3.1% | 11.5% | 5.7% | 3.8% | 2,4,2,2,2 | 0.049 |
| ecapa[window_sec=1.5,hop_sec=0.25] | 2.7% | 0.8% | 13.7% | 7.9% | 2.9% | 3,2,2,2,2 | 0.073 |
| ecapa | 2.6% | 0.8% | 14.2% | 8.4% | 3.4% | 3,2,2,2,2 | 0.028 |
