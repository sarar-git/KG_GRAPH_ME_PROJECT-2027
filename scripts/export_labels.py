"""Phase 4, step 1: make the blinded labelling workbook for the two reviewers.

Usage: python scripts/export_labels.py --run main
Output: labels/<run>_labelling.xlsx with sheets
  Instructions  how to label
  Claims        one row per atomic claim; reviewers fill reviewer_1 and reviewer_2 (S, P, C, U or X)
  Evidence      the retrieved evidence and the full original reviews, per response code
  Key           hidden: which group each response code belongs to (do not open while labelling)
Response codes are shuffled so reviewers cannot tell Standard RAG from TrustRAG by order.
"""
import _path  # noqa
import argparse
import json
import os
import random

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from trustrag.claims import split_claims
from trustrag.config import ROOT, data_path, load_config
from trustrag.data import load_jsonl

INSTRUCTIONS = [
    ["How to label (each reviewer works alone, without looking at the other reviewer's column)"],
    ["1. Read the claim, then open the Evidence sheet rows with the same response_code."],
    ["2. Compare the claim with the retrieved evidence AND the original reviews of the product named."],
    ["3. Write one letter in your column:"],
    ["   S = supported: the evidence clearly says this"],
    ["   P = partially supported: only part of the claim is backed, or the evidence is mixed"],
    ["   C = contradicted: the evidence says the opposite"],
    ["   U = unsupported: the evidence does not mention it (a hallucination)"],
    ["   X = not a claim: greeting, heading or question; excluded from Ntot"],
    ["4. After both reviewers finish, discuss rows where the letters differ and write the agreed letter in final_label."],
    ["Faithfulness F = Nsup / Ntot x 100 (S only). Hallucination rate H = Nhal / Ntot x 100 (C + U)."],
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    cfg = load_config()
    run_dir = os.path.join(ROOT, "results", a.run)
    reviews = {r["review_id"]: r for r in load_jsonl(data_path(cfg, "reviews.jsonl"))}

    responses = []
    for group, name in [(1, "standard_rag"), (2, "trustrag")]:
        p = os.path.join(run_dir, f"{name}.jsonl")
        if os.path.exists(p):
            responses += [(group, r) for r in load_jsonl(p)]
    if not responses:
        raise SystemExit(f"No results in {run_dir}. Run scripts/run_experiment.py first.")
    rng = random.Random(a.seed)
    rng.shuffle(responses)

    claims, evidence, key = [], [], []
    for n, (group, r) in enumerate(responses, 1):
        code = f"R{n:03d}"
        key.append({"response_code": code, "query_id": r["query_id"], "group": group,
                    "group_name": "Standard RAG" if group == 1 else "TrustRAG"})
        if group == 1:
            items = [{"text": s} for s in split_claims(r["response"])]
            ev_ids = [(e["eid"], e["product"], e["text"]) for e in r["evidence"]]
        else:
            items = []
            for p in r["products"]:
                for s in p.get("sentences", []):
                    if not s.get("dropped"):
                        items.append({"text": s["text"], "product": p["title"], **{k: s.get(k) for k in
                                      ("label", "rho", "v", "delta", "m", "z", "kappa")}})
            ev_ids = [(e["eid"], e["product"], e["text"]) for e in r["evidence"]]
        for j, it in enumerate(items, 1):
            cid = f"{code}-{j:02d}"
            claims.append({"claim_id": cid, "response_code": code, "query_id": r["query_id"], "query": r["query"],
                           "claim": it["text"], "reviewer_1": "", "reviewer_2": "", "final_label": "", "notes": ""})
            key[-1].setdefault("claims", []).append({"claim_id": cid, "verifier_label": it.get("label"),
                                                     **{k: it.get(k) for k in ("rho", "v", "delta", "m", "z", "kappa")}})
        seen = set()
        for eid, prod, text in ev_ids:
            if eid in seen:
                continue
            seen.add(eid)
            full = reviews.get(eid, {})
            evidence.append({"response_code": code, "evidence_id": eid, "product": prod, "retrieved_text": text,
                             "original_review": (full.get("text") or "")[:3000], "rating": full.get("rating")})

    key_rows = []
    for k in key:
        for c in k.pop("claims", []) or [{}]:
            key_rows.append({**k, **c})
    claims_df = pd.DataFrame(claims).sort_values(["response_code", "claim_id"])
    os.makedirs(os.path.join(ROOT, "labels"), exist_ok=True)
    out = os.path.join(ROOT, "labels", f"{a.run}_labelling.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        pd.DataFrame(INSTRUCTIONS).to_excel(xw, sheet_name="Instructions", index=False, header=False)
        claims_df.to_excel(xw, sheet_name="Claims", index=False)
        pd.DataFrame(evidence).to_excel(xw, sheet_name="Evidence", index=False)
        pd.DataFrame(key_rows).to_excel(xw, sheet_name="Key", index=False)
    wb = load_workbook(out)
    ws = wb["Claims"]
    dv = DataValidation(type="list", formula1='"S,P,C,U,X"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"F2:H{ws.max_row}")
    for col, w in zip("ABCDEFGHI", [12, 13, 9, 40, 80, 11, 11, 11, 30]):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        row[4].alignment = Alignment(wrap_text=True, vertical="top")
    fill = PatternFill("solid", fgColor="FFF2CC")
    for c in ("F", "G", "H"):
        ws[f"{c}1"].fill = fill
        ws[f"{c}1"].font = Font(bold=True)
    ws.freeze_panes = "E2"
    ev = wb["Evidence"]
    for col, w in zip("ABCDEF", [13, 14, 35, 60, 90, 7]):
        ev.column_dimensions[col].width = w
    for row in ev.iter_rows(min_row=2):
        for c in (row[3], row[4]):
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wb["Key"].sheet_state = "hidden"
    wb["Instructions"].column_dimensions["A"].width = 110
    wb.save(out)
    print(f"{len(claims)} claims from {len(responses)} responses -> {out}")
    print("Give each reviewer a copy, or let them fill their own column in one shared copy without looking at the other.")
