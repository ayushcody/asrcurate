# Cascade analysis (specialist-only gate)

Universe: 1947 non-hard-fail segments, 4.91 h (hard-fails excluded). Reference (full panel): accepted 79.3%, review 9.1%, rejected 11.6% of hours. No human labels.

Gate = specialist ctc_score >= t, ctc_oov <= 0.3, plus (combined) clean LID and specialist-text sanity checks. Saving = decode minutes, MMS+specialist always run.

| gate | t | skip % seg | skip % hrs | time saved % | accepted / review / rejected % of skipped hrs | non-acc hrs |
|---|---|---|---|---|---|---|
| ctc | -1.0 | 44 | 54 | 35 | 98.7 / 1.3 / 0.1 | 0.036 |
| ctc | -1.5 | 63 | 73 | 47 | 96.9 / 2.9 / 0.2 | 0.109 |
| ctc | -2.0 | 72 | 80 | 51 | 93.7 / 6.0 / 0.3 | 0.247 |
| ctc+lid+text | None | 72 | 86 | 55 | 86.8 / 5.6 / 7.6 | 0.558 |
| ctc+lid+text | -0.8 | 30 | 39 | 25 | 99.8 / 0.2 / 0.0 | 0.005 |
| ctc+lid+text | -1.0 | 41 | 52 | 33 | 99.6 / 0.3 / 0.1 | 0.009 |
| ctc+lid+text | -1.25 | 50 | 62 | 40 | 99.4 / 0.5 / 0.1 | 0.017 |
| ctc+lid+text | -1.5 | 56 | 69 | 45 | 98.5 / 1.5 / 0.1 | 0.053 |
| ctc+lid+text | -2.0 | 63 | 75 | 48 | 95.7 / 4.1 / 0.1 | 0.157 |
| ctc+lid+text | -3.0 | 67 | 79 | 51 | 93.0 / 5.5 / 1.4 | 0.270 |

Rec ctc@<=2.0%: t=-1.25: skip 55% segs/65% hrs, saves 42% decode (T4 48%), non-acc 0.060 h = 1.88%; reasons: lid_ctc_conflict 0.039h, lid_models_disagree 0.036h, agreement_above_accept_threshold 0.018h
Rec ctc+lid+text@<=1.0%: t=-1.25: skip 50% segs/62% hrs, saves 40% decode (T4 46%), non-acc 0.017 h = 0.56%; reasons: agreement_above_accept_threshold 0.014h, low_confidence_score 0.002h, score_in_review_band 0.001h
Rec ctc+lid+text@<=2.0%: t=-1.5: skip 56% segs/69% hrs, saves 45% decode (T4 51%), non-acc 0.053 h = 1.54%; reasons: agreement_above_accept_threshold 0.046h, score_in_review_band 0.002h, low_confidence_score 0.002h
Source-clustered bootstrap 95% CI of non-accepted % at the combined <=2% point: 0.7-2.8% (65 sources).
Per language at that gate (skip % hrs / non-acc % of skipped; * = n<50): bn 50/3.4; en* 18/0.0; gu 49/4.5; hi 72/0.0; kn 91/0.9; pa* 30/0.0; ta 62/2.1; te 1/100.0

Caveat: the reference is the full panel's own decision, not human truth; details in the JSON.
