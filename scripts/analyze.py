"""Phase 4, step 2: everything for the Result section from the labelled workbook.

Usage: python scripts/analyze.py --labels labels/main_labelling.xlsx
Outputs in analysis/<name>/:
  kappa.txt                    Cohen's kappa between reviewer_1 and reviewer_2
  disagreements.csv            rows to discuss (fill final_label in the workbook, then re-run)
  table1_per_query.csv         Table 1: F and H of every query for both groups
  table2_group_statistics.csv  Table 2: N, mean, SD, SE mean (as SPSS "Group Statistics")
  table3_ttest.csv             Table 3: Levene's test + independent samples t-test (equal variances assumed / not)
  paired_ttest.txt             supplementary paired t-test (same 26 queries in both groups)
  spss_input.csv + ttest.sps   load in SPSS: File > Open > Data, then run the syntax
  fig4_mean_faithfulness.png   Fig. 4: mean F and H with +/- 1 SD error bars
  calibration.txt + fig_reliability.png   ECE, Brier score and reliability diagram of TrustRAG's kappa
"""
import _path  # noqa
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from trustrag.config import ROOT

VALID = {"S", "P", "C", "U", "X"}


def clean(x):
    x = str(x).strip().upper()[:1] if pd.notna(x) else ""
    return x if x in VALID else ""


def ece_brier(conf, correct, bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if m.sum():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
            rows.append((conf[m].mean(), correct[m].mean(), int(m.sum())))
    return ece, float(np.mean((conf - correct) ** 2)), rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="workbook with reviewer_1 filled (and reviewer_2, if both used one copy)")
    ap.add_argument("--reviewer2", help="optional: reviewer 2's own copy; its labels go into reviewer_2")
    ap.add_argument("--key", help="optional: the original workbook with the hidden Key sheet, "
                                  "if the reviewers were given copies without it")
    a = ap.parse_args()
    name = os.path.splitext(os.path.basename(a.labels))[0].replace("_labelling", "")
    out = os.path.join(ROOT, "analysis", name)
    os.makedirs(out, exist_ok=True)
    claims = pd.read_excel(a.labels, sheet_name="Claims")
    key = pd.read_excel(a.key or a.labels, sheet_name="Key")
    if a.reviewer2:
        r2 = pd.read_excel(a.reviewer2, sheet_name="Claims")
        # reviewer 2 may have typed in either column of their own copy
        r2["lab"] = r2["reviewer_2"].where(r2["reviewer_2"].notna(), r2["reviewer_1"])
        claims["reviewer_2"] = claims["claim_id"].map(dict(zip(r2.claim_id, r2.lab)))
    for c in ("reviewer_1", "reviewer_2", "final_label"):
        claims[c] = claims[c].map(clean)

    # ---- inter-rater agreement
    both = claims[(claims.reviewer_1 != "") & (claims.reviewer_2 != "")]
    lines = []
    if len(both):
        k = cohen_kappa_score(both.reviewer_1, both.reviewer_2)
        lines.append(f"Cohen's kappa = {k:.3f} over {len(both)} claims labelled by both reviewers")
        lines.append(f"Raw agreement = {(both.reviewer_1 == both.reviewer_2).mean() * 100:.1f}%")
    else:
        lines.append("Only one reviewer column is filled: kappa cannot be computed.")
    dis = claims[(claims.reviewer_1 != "") & (claims.reviewer_2 != "") & (claims.reviewer_1 != claims.reviewer_2)]
    dis[dis.final_label == ""].to_csv(os.path.join(out, "disagreements.csv"), index=False)
    open(os.path.join(out, "kappa.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- final label: agreed letter, else final_label from the discussion, else reviewer_1 alone
    def final(r):
        if r.final_label:
            return r.final_label
        if r.reviewer_1 and (r.reviewer_1 == r.reviewer_2 or not r.reviewer_2):
            return r.reviewer_1
        return ""
    claims["label"] = claims.apply(final, axis=1)
    pending = claims[claims.label == ""]
    if len(pending):
        print(f"WARNING: {len(pending)} claims have no final label yet (unlabelled or unresolved). "
              "They are left out until resolved; see disagreements.csv.")
    lab = claims[claims.label.isin(["S", "P", "C", "U"])]
    groups = key.drop_duplicates("response_code")[["response_code", "query_id", "group", "group_name"]]

    # ---- per query F and H, Eq. (6) and (7)
    rows = []
    for _, g in groups.iterrows():
        c = lab[lab.response_code == g.response_code]
        ntot = len(c)
        nsup = int((c.label == "S").sum())
        nhal = int(c.label.isin(["C", "U"]).sum())
        rows.append({"query_id": g.query_id, "group": int(g.group), "group_name": g.group_name, "Ntot": ntot,
                     "Nsup": nsup, "Npartial": int((c.label == "P").sum()), "Nhal": nhal,
                     "faithfulness": round(nsup / ntot * 100, 2) if ntot else np.nan,
                     "hallucination": round(nhal / ntot * 100, 2) if ntot else np.nan})
    pq = pd.DataFrame(rows).sort_values(["query_id", "group"])
    queries = claims.drop_duplicates("query_id").set_index("query_id")["query"]
    t1 = pq.pivot(index="query_id", columns="group_name", values=["faithfulness", "hallucination", "Ntot"])
    t1.columns = [f"{m} ({g})" for m, g in t1.columns]
    t1.insert(0, "query", queries.reindex(t1.index))
    t1.to_csv(os.path.join(out, "table1_per_query.csv"))
    pq.to_csv(os.path.join(out, "per_response_counts.csv"), index=False)

    # ---- SPSS input + syntax
    spss = pq[["query_id", "group", "faithfulness", "hallucination"]].dropna()
    spss.to_csv(os.path.join(out, "spss_input.csv"), index=False)
    open(os.path.join(out, "ttest.sps"), "w").write(
        "* Group: 1 = Standard RAG, 2 = TrustRAG.\n"
        "VALUE LABELS group 1 'Standard RAG' 2 'TrustRAG'.\n"
        "T-TEST GROUPS=group(1 2)\n  /MISSING=ANALYSIS\n  /VARIABLES=faithfulness hallucination\n"
        "  /CRITERIA=CI(.95).\n")

    # ---- Table 2 and Table 3 (same quantities SPSS prints)
    t2, t3, paired = [], [], []
    for var in ("faithfulness", "hallucination"):
        x1 = spss[spss.group == 1][var].values
        x2 = spss[spss.group == 2][var].values
        for g, x in [("Standard RAG", x1), ("TrustRAG", x2)]:
            t2.append({"variable": var, "group": g, "N": len(x), "mean": round(x.mean(), 2),
                       "std_deviation": round(x.std(ddof=1), 2), "std_error_mean": round(stats.sem(x), 2),
                       "variance": round(x.var(ddof=1), 2), "min": x.min(), "max": x.max()})
        lev = stats.levene(x1, x2, center="mean")
        for eq in (True, False):
            t = stats.ttest_ind(x1, x2, equal_var=eq)
            diff = x1.mean() - x2.mean()
            if eq:
                n1, n2 = len(x1), len(x2)
                df = n1 + n2 - 2
                sp = np.sqrt(((n1 - 1) * x1.var(ddof=1) + (n2 - 1) * x2.var(ddof=1)) / df)
                se = sp * np.sqrt(1 / n1 + 1 / n2)
            else:
                v1, v2 = x1.var(ddof=1) / len(x1), x2.var(ddof=1) / len(x2)
                se = np.sqrt(v1 + v2)
                df = (v1 + v2) ** 2 / (v1 ** 2 / (len(x1) - 1) + v2 ** 2 / (len(x2) - 1))
            ci = stats.t.ppf(0.975, df) * se
            t3.append({"variable": var, "variances": "assumed equal" if eq else "not assumed equal",
                       "levene_F": round(lev.statistic, 3) if eq else "", "levene_sig": round(lev.pvalue, 3) if eq else "",
                       "t": round(t.statistic, 3), "df": round(df, 2), "sig_2_tailed": round(t.pvalue, 4),
                       "mean_difference": round(diff, 2), "std_error_difference": round(se, 2),
                       "ci95_lower": round(diff - ci, 2), "ci95_upper": round(diff + ci, 2)})
        both_q = pq.pivot(index="query_id", columns="group", values=var).dropna()
        if len(both_q) > 1:
            pt = stats.ttest_rel(both_q[1], both_q[2])
            paired.append(f"{var}: paired t({len(both_q) - 1}) = {pt.statistic:.3f}, p = {pt.pvalue:.4f}")
    pd.DataFrame(t2).to_csv(os.path.join(out, "table2_group_statistics.csv"), index=False)
    pd.DataFrame(t3).to_csv(os.path.join(out, "table3_ttest.csv"), index=False)
    open(os.path.join(out, "paired_ttest.txt"), "w").write("\n".join(paired) + "\n")

    # ---- Fig. 4
    t2d = pd.DataFrame(t2)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    xs = np.arange(2)
    for i, (var, color) in enumerate([("faithfulness", "#2a5d9f"), ("hallucination", "#c0504d")]):
        d = t2d[t2d.variable == var]
        ax.bar(xs + (i - 0.5) * 0.36, d["mean"], 0.36, yerr=d["std_deviation"], capsize=5, color=color,
               label="Faithfulness (%)" if i == 0 else "Hallucination rate (%)")
    ax.set_xticks(xs, ["Standard RAG", "TrustRAG"])
    ax.set_ylabel("Mean (%) ± 1 SD")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Mean faithfulness and hallucination rate (N = {len(spss) // 2} queries per group)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig4_mean_faithfulness.png"), dpi=300)

    # ---- calibration of kappa (TrustRAG claims with a final label)
    kc = key.dropna(subset=["kappa"]).merge(lab[["claim_id", "label"]], on="claim_id")
    if len(kc) >= 10:
        correct = (kc.label == "S").astype(float)
        e, b, bins = ece_brier(kc.kappa, correct)
        open(os.path.join(out, "calibration.txt"), "w").write(
            f"TrustRAG claims with kappa and a final label: {len(kc)}\nECE = {e:.4f}\nBrier score = {b:.4f}\n")
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
        ax.plot([r[0] for r in bins], [r[1] for r in bins], "o-", color="#2a5d9f", label="TrustRAG κ")
        ax.set_xlabel("Confidence κ"); ax.set_ylabel("Fraction of claims labelled supported")
        ax.legend(frameon=False); plt.tight_layout()
        plt.savefig(os.path.join(out, "fig_reliability.png"), dpi=300)
        print(f"ECE = {e:.4f}, Brier = {b:.4f}")
    print(pd.DataFrame(t2).to_string(index=False))
    print(pd.DataFrame(t3)[["variable", "variances", "t", "df", "sig_2_tailed", "mean_difference"]].to_string(index=False))
    print(f"All tables and figures in {out}")
