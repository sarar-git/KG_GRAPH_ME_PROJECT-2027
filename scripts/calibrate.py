"""Phase 4, optional: fit theta of Eq. (4) and the isotonic map g of Eq. (5) on the labelled DEV queries.

Steps: python scripts/run_experiment.py --queries queries/dev_queries.csv --run dev --systems trustrag
       python scripts/export_labels.py --run dev      (label the dev claims, one reviewer is enough)
       python scripts/calibrate.py --labels labels/dev_labelling.xlsx
Writes data/calibration.pkl; the pipeline then uses the fitted theta and kappa = g(z).
Re-run the 26 test queries afterwards (delete results/main/trustrag.jsonl first) so they use the calibration.
"""
import _path  # noqa
import argparse
import pickle

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from trustrag.config import data_path, load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    cfg = load_config()
    claims = pd.read_excel(a.labels, sheet_name="Claims")
    key = pd.read_excel(a.labels, sheet_name="Key").dropna(subset=["z"])
    lab = claims.assign(label=claims.final_label.astype(object).where(claims.final_label.notna(), claims.reviewer_1).astype(str).str.strip().str.upper().str[:1])
    d = key.merge(lab[["claim_id", "label"]], on="claim_id")
    d = d[d.label.isin(["S", "P", "C", "U"])]
    if len(d) < 20 or d.label.eq("S").nunique() < 2:
        raise SystemExit(f"Need at least 20 labelled claims with both supported and not-supported cases (have {len(d)}).")
    X = d[["v", "rho", "delta", "m"]].values
    y = (d.label == "S").astype(int).values
    lr = LogisticRegression().fit(X, y)
    theta = [float(lr.intercept_[0])] + [float(c) for c in lr.coef_[0]]
    z = 1 / (1 + np.exp(-(theta[0] + X @ np.array(theta[1:]))))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(z, y)
    with open(data_path(cfg, "calibration.pkl"), "wb") as f:
        pickle.dump({"theta": theta, "isotonic": iso, "n": len(d)}, f)
    print(f"Fitted on {len(d)} dev claims. theta0..theta4 = {[round(t, 3) for t in theta]}")
    print("Saved data/calibration.pkl")
