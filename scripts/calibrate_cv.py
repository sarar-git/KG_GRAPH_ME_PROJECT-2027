"""Cross-validated calibration of TrustRAG's confidence (Eqs. 4 and 5) on the already-labelled test claims.

No extra labelling is needed. The labelled TrustRAG claims are split into 5 folds by query (GroupKFold, so
claims of one query are never in both the fitting and the evaluation part). In each fold, theta of Eq. (4)
is fitted by logistic regression on (v, rho, delta, m) and the isotonic map g of Eq. (5) on the fitted z;
both are then applied to the held-out fold. ECE and Brier score are reported before (default theta, kappa = z)
and after (cross-validated) calibration, with a reliability diagram. theta fitted on all claims is also given.

Usage: python scripts/calibrate_cv.py --labels labels/main_labelling.xlsx [--key MASTER.xlsx]
Writes analysis/<name>/calibration_cv.txt and fig_reliability_cv.png
"""
import _path  # noqa
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from analyze import clean, ece_brier
from trustrag.config import ROOT


def fit(X, y):
    lr = LogisticRegression().fit(X, y)
    z = lr.predict_proba(X)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(z, y)
    return lr, iso


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--key", help="workbook with the Key sheet, if --labels has none")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    name = os.path.splitext(os.path.basename(a.labels))[0].replace("_labelling", "")
    out = os.path.join(ROOT, "analysis", name)
    os.makedirs(out, exist_ok=True)

    claims = pd.read_excel(a.labels, sheet_name="Claims")
    key = pd.read_excel(a.key or a.labels, sheet_name="Key")
    for c in ("reviewer_1", "reviewer_2", "final_label"):
        claims[c] = claims[c].map(clean)
    claims["label"] = [f or (r1 if r1 == r2 or not r2 else "") for f, r1, r2 in
                       zip(claims.final_label, claims.reviewer_1, claims.reviewer_2)]
    d = key.dropna(subset=["z", "v", "rho", "delta", "m"]).merge(claims[["claim_id", "label"]], on="claim_id")
    d = d[d.label.isin(["S", "P", "C", "U"])].reset_index(drop=True)
    X = d[["v", "rho", "delta", "m"]].astype(float).values
    y = (d.label == "S").astype(int).values
    groups = d.query_id.values

    cv = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=a.folds).split(X, y, groups):
        lr, iso = fit(X[tr], y[tr])
        cv[te] = iso.predict(lr.predict_proba(X[te])[:, 1])

    raw = d["kappa"].astype(float).fillna(d["z"]).values
    e0, b0, r0 = ece_brier(raw, y)
    e1, b1, r1 = ece_brier(cv, y)
    lr_all, _ = fit(X, y)
    theta = [float(lr_all.intercept_[0])] + [float(c) for c in lr_all.coef_[0]]
    base = y.mean()

    lines = [f"TrustRAG claims with confidence features and a final label: {len(d)} "
             f"({int(y.sum())} supported, base rate {base:.3f})",
             f"Before calibration (default theta, kappa = z):  ECE = {e0:.4f}, Brier = {b0:.4f}",
             f"After {a.folds}-fold cross-validated calibration (fitted theta + isotonic g, folds grouped by query):"
             f"  ECE = {e1:.4f}, Brier = {b1:.4f}",
             f"Discrimination (ROC-AUC of confidence vs supported): before = {roc_auc_score(y, raw):.3f}, "
             f"after = {roc_auc_score(y, cv):.3f}",
             f"Reference: always predicting the base rate gives Brier = {base * (1 - base):.4f}",
             "theta0..theta4 fitted on all claims (intercept, v, rho, delta, m) = "
             + ", ".join(f"{t:.3f}" for t in theta)]
    open(os.path.join(out, "calibration_cv.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=300)
    ax.plot([0, 1], [0, 1], "--", color="#888", label="Perfect calibration")
    for rows, lab, col in [(r0, f"Before (ECE {e0:.2f})", "#c0504d"), (r1, f"After, cross-validated (ECE {e1:.2f})", "#2b5c9e")]:
        if rows:
            ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", color=col, label=lab)
    ax.set_xlabel("Confidence κ")
    ax.set_ylabel("Fraction of claims labelled supported")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_reliability_cv.png"))
    print(f"Wrote {out}/calibration_cv.txt and fig_reliability_cv.png")
