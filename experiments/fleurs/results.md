# FLEURS benchmark: word / character error rate per model and language

Lower is better. WER / CER on utterances whose reference has no digits (digit-vs-word spelling is a convention, not an error); `n` clips per language. Best model per language in bold.

| language | n | indicconformer | indicconformer_ctc | indicconformer_rnnt | indictranscribe | mms | qwen | whisper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hi | 44 | 9.3% / 2.8% | 10.0% / 2.7% | 9.3% / 2.8% | **8.8% / 2.7%** | 17.5% / 4.9% | 12.8% / 4.6% | 26.5% / 9.4% |
| kn | 43 | 13.7% / 1.7% | 13.1% / 1.8% | 13.7% / 1.7% | **11.6% / 2.1%** | 25.8% / 3.7% | — | 66.5% / 25.6% |
| gu | 33 | 12.1% / 2.6% | 13.0% / 2.7% | 12.1% / 2.6% | **10.9% / 2.2%** | 23.7% / 5.6% | — | 65.1% / 41.3% |
| bn | 39 | 10.7% / 2.0% | 11.1% / 2.1% | 10.7% / 2.0% | **9.2% / 1.5%** | 23.0% / 5.4% | — | 74.9% / 35.3% |
| ta | 37 | 26.5% / 9.3% | 28.3% / 9.5% | 26.5% / 9.3% | **22.9% / 9.7%** | 41.3% / 12.6% | — | 51.8% / 13.7% |
| te | 40 | 15.4% / 3.7% | 15.7% / 3.9% | 15.4% / 3.7% | **14.2% / 3.5%** | 31.5% / 6.3% | — | 106.2% / 76.0% |
| mr | 36 | 14.5% / 3.0% | 17.3% / 3.4% | 14.5% / 3.0% | **14.0% / 3.0%** | 28.5% / 6.2% | — | 77.0% / 24.0% |
| en | 40 | — | — | — | 3.6% / 1.2% | 10.2% / 3.5% | **2.1% / 0.9%** | 3.9% / 1.4% |

Caveats: read speech (best case for every model); MMS-1B-all was fine-tuned on FLEURS, so its numbers are optimistic; first-N test utterances only.
