"""Quick check from the terminal: python scripts/ask.py "quiet ice maker for an apartment" """
import _path  # noqa
import json
import sys

from trustrag.config import load_config
from trustrag.models import load_models
from trustrag.pipeline import Engine, build_trustrag_graph, trustrag

cfg = load_config()
emb, nli, llm = load_models(cfg)
eng = Engine(cfg, emb, nli, llm)
q = " ".join(sys.argv[1:]) or "quiet ice maker for an apartment"
print("=== Standard RAG ===\n" + eng.standard_rag(q)["response"])
r = trustrag(eng, build_trustrag_graph(eng), q)
print("\n=== TrustRAG ===")
for p in r["products"]:
    print(f"\n{p['title'][:90]}  (confidence {p.get('kappa_product')})")
    for c in p["claims"]:
        print(f"  claim: {c['text']}  -> {c.get('label')}  kappa={c.get('kappa')}")
    for s in p.get("sentences", []):
        print(f"  {'[DROPPED] ' if s['dropped'] else ''}{s['text']}  -> {s.get('label')}  kappa={s.get('kappa')}")
print("\nTimings:", json.dumps(r["timings"]))
