"""Phase 1, step 2: build the knowledge graph, the evidence units and the FAISS/BM25 index.
Usage: python scripts/build_kg.py            (add --neo4j to also write a Cypher file for Neo4j)
"""
import _path  # noqa
import json
import sys

from trustrag.config import data_path, load_config
from trustrag.data import load_jsonl
from trustrag.index import build_index
from trustrag.kg import build_kg, export_neo4j_cypher, kg_stats
from trustrag.models import load_models

if __name__ == "__main__":
    cfg = load_config()
    products = load_jsonl(data_path(cfg, "products.jsonl"))
    reviews = load_jsonl(data_path(cfg, "reviews.jsonl"))
    G, units = build_kg(cfg, products, reviews)
    stats = kg_stats(G)
    stats["evidence_units"] = len(units)
    stats["products"] = len(products)
    stats["reviews"] = len(reviews)
    print(json.dumps(stats, indent=2))
    with open(data_path(cfg, "kg_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    emb, _, _ = load_models(cfg, need_llm=False, need_nli=False)
    build_index(cfg, emb, units, products)
    print("Index built.")
    if "--neo4j" in sys.argv:
        export_neo4j_cypher(G, data_path(cfg, "kg_neo4j.cypher"))
        print("Cypher written to data/kg_neo4j.cypher")
