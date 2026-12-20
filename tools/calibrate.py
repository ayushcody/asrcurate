"""Fit the decision score on human labels and measure how good the filter is.

Input: labels exported by tools/review_page.py (audit mode is the unbiased one). Verdicts: correct/minor count
as good; wrong, wrong_language, not_speech as bad; cant_judge is ignored. For the human-measured error
rates and model leaderboard use tools/audit_score.py on the same file.
Output: configs/calibration.json (logistic model + thresholds), and a printed
evaluation of the accept decision:
  * precision of `accepted` (share of accepted transcripts a human called correct/minor)
  * recall of good transcripts
  * CER of accepted transcripts against human corrections, where given

    python tools/calibrate.py --labels ~/Downloads/labels_audit.json --target-precision 0.95
then set `decide.calibration_model: configs/calibration.json` and re-run `decide` + `export`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrcurate.common import load_config, read_jsonl  # noqa: E402
from asrcurate.stages.decide import FEATURES, features  # noqa: E402
from asrcurate.textnorm import cer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--out", default="configs/calibration.json")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rows = {r["segment_id"]: r for r in read_jsonl(cfg.p("work_dir") / "decide" / "manifest.jsonl")}
    labels = json.loads(Path(a.labels).expanduser().read_text())["labels"]
    data = [(rows[k], v) for k, v in labels.items() if k in rows and v.get("verdict") and v["verdict"] != "cant_judge"]
    if len(data) < 20:
        sys.exit(f"only {len(data)} labelled items; label at least 20 (ideally 100+)")

    good = lambda v: v["verdict"] in ("correct", "minor")  # noqa: E731
    y = np.array([1 if good(v) else 0 for _, v in data])
    vetoed = np.array([bool(r.get("hard_fail") or r.get("checks_failed")) for r, _ in data])

    # 1) how good are the vetoes? (should almost never veto a good transcript)
    print(f"labelled: {len(data)}  good: {y.sum()}  bad: {len(y) - y.sum()}")
    if vetoed.any():
        print(f"vetoed segments that humans called good: {int(y[vetoed].sum())}/{int(vetoed.sum())}")

    # 2) current pipeline decision quality
    acc = np.array([r["status"] == "accepted" for r, _ in data])
    report("current decision", y, acc, data)

    # 3) fit the score on non-vetoed items
    X = np.array([[features(r)[f] for f in FEATURES] for r, _ in data])
    m = ~vetoed
    if len(set(y[m])) < 2:
        sys.exit("labels on non-vetoed items are all one class; label more varied items")
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
    p = cross_val_predict(clf, X[m], y[m], cv=min(5, int(min(y[m].sum(), (1 - y[m]).sum()))), method="predict_proba")[:, 1]
    # accept threshold: lowest score whose accepted set still meets the target precision (cross-validated)
    thr = 0.99
    for t in np.linspace(0.3, 0.99, 70):
        sel = p >= t
        if sel.sum() >= 5 and y[m][sel].mean() >= a.target_precision:
            thr = float(t)
            break
    clf.fit(X[m], y[m])
    model = {"intercept": float(clf.intercept_[0]), "coef": dict(zip(FEATURES, map(float, clf.coef_[0])))}
    cal = {"model": model, "accept_score": round(thr, 3), "review_score": round(max(0.2, thr - 0.35), 3),
           "n_labels": int(m.sum()), "target_precision": a.target_precision}
    Path(a.out).write_text(json.dumps(cal, indent=2))
    sel = np.zeros(len(y), bool)
    sel[np.where(m)[0]] = p >= thr
    report(f"calibrated (cross-validated, threshold {thr:.2f})", y, sel, data)
    print("coefficients:", {k: round(v, 2) for k, v in model["coef"].items()})
    print(f"wrote {a.out}; set decide.calibration_model to use it")


def report(name, y, accepted, data):
    tp = int((accepted & (y == 1)).sum())
    prec = tp / accepted.sum() if accepted.sum() else float("nan")
    rec = tp / y.sum() if y.sum() else float("nan")
    cers = [cer(v["corrected"], r.get("text") or "") for (r, v), a in zip(data, accepted) if a and v.get("corrected")]
    print(f"[{name}] accepted {int(accepted.sum())}  precision {prec:.3f}  recall {rec:.3f}"
          + (f"  CER vs human corrections {np.mean(cers):.3f} (n={len(cers)})" if cers else ""))


if __name__ == "__main__":
    main()
