"""Phase 2: run Group 1 (Standard RAG) and Group 2 (TrustRAG) on a query file.

Usage:
  python scripts/run_experiment.py                                  # 26 test queries, both systems
  python scripts/run_experiment.py --queries queries/dev_queries.csv --run dev
  python scripts/run_experiment.py --run no_kg --systems trustrag --set ablation.use_kg=false
  python scripts/run_experiment.py --run k5 --systems trustrag --set retrieval.K=5
Outputs results/<run>/<system>.jsonl (one line per query) and results/<run>/config_used.yaml.
Re-running skips queries already done, so you can stop and resume.
"""
import _path  # noqa
import argparse
import csv
import json
import os
import time

import yaml

from trustrag.config import ROOT, load_config
from trustrag.models import check_ollama, load_models
from trustrag.pipeline import Engine, build_trustrag_graph, trustrag


def parse_value(v):
    try:
        return yaml.safe_load(v)
    except Exception:  # noqa
        return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=os.path.join(ROOT, "queries", "test_queries.csv"))
    ap.add_argument("--run", default="main")
    ap.add_argument("--systems", default="standard_rag,trustrag")
    ap.add_argument("--set", action="append", default=[], help="config override, e.g. retrieval.K=5")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries (for a quick check)")
    a = ap.parse_args()
    cfg = load_config(a.config, {k: parse_value(v) for k, v in (s.split("=", 1) for s in a.set)})
    if cfg["models"].get("llm_preview"):
        raise SystemExit("llm_preview is true in config.yaml: set it to false before running experiments.")
    if cfg["models"]["backend"] == "real":
        ok, info = check_ollama(cfg)
        if not ok:
            raise SystemExit(f"Ollama model '{cfg['models']['llm']}' not reachable at {cfg['models']['ollama_url']}: {info}")
    out_dir = os.path.join(ROOT, "results", a.run)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config_used.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    with open(a.queries, encoding="utf-8") as f:
        queries = list(csv.DictReader(f))[: a.limit]
    print("Loading models and indexes ...")
    emb, nli, llm = load_models(cfg)
    eng = Engine(cfg, emb, nli, llm)
    graph = build_trustrag_graph(eng)
    for system in a.systems.split(","):
        path = os.path.join(out_dir, f"{system}.jsonl")
        done = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                done = {json.loads(l)["query_id"] for l in f if l.strip()}
        for q in queries:
            if q["query_id"] in done:
                continue
            t0 = time.time()
            res = eng.standard_rag(q["query"]) if system == "standard_rag" else trustrag(eng, graph, q["query"])
            res["query_id"] = q["query_id"]
            res["model"] = cfg["models"]["llm"]
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, default=float) + "\n")
            print(f"[{system}] {q['query_id']} done in {time.time() - t0:.1f}s")
    print(f"Results in {out_dir}")
