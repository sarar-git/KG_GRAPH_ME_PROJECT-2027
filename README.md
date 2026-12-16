# TrustRAG Lite — Phase 1: setup, data and knowledge graph

Phase 1 turns one Amazon Reviews 2023 category (Appliances) into the TrustRAG product knowledge graph
and the FAISS + BM25 search index. Phases 2 to 4 (pipelines, demo, analysis) come after this works on your laptop.

Everything runs locally. No OpenAI key is needed: the language model will be a small local model through
Ollama (Phase 2), which fits a 4 GB graphics card.

## 1. Install (about 15 minutes)

1. Install Python 3.10, 3.11 or 3.12 from python.org (tick "Add Python to PATH" on Windows).
2. Open a terminal in this folder and run:

```
python -m venv .venv
.venv\Scripts\activate          (Windows)      or      source .venv/bin/activate   (Linux/Mac)
pip install -r requirements.txt
```

3. Install Ollama from https://ollama.com/download and pull the model now, so it is ready for Phase 2:

```
ollama pull qwen2.5:3b
```

## 2. Get the data (about 20 to 40 minutes, mostly download)

```
python scripts/prepare_data.py
```

This downloads `meta_Appliances.jsonl.gz` and `Appliances.jsonl.gz` from the McAuley Lab site
(https://amazon-reviews-2023.github.io) into `data/raw/`, then keeps the 400 most-rated products that have
at least 15 usable reviews, with at most 25 reviews each. Output: `data/products.jsonl` and `data/reviews.jsonl`.
To change the category or the sample size, edit `config.yaml`.

## 3. Build the knowledge graph and index (about 5 to 15 minutes on CPU)

```
python scripts/build_kg.py            (add --neo4j to also write data/kg_neo4j.cypher for Neo4j)
python scripts/make_kg_figure.py      (writes figures/fig2_kg_schema.png = Fig. 2 of the paper)
python scripts/sysinfo.py             (prints processor, RAM, GPU and versions for the testing-setup paragraph)
```

`build_kg.py` prints the node and edge counts; they are also saved in `data/kg_stats.json` for the dataset table.

## What Phase 1 builds

| Node type | How it is made |
| --- | --- |
| Product | one per parent_asin, with title, price and rating |
| ProductVersion | one per asin (variant) that has a review |
| Review | one per kept review, with rating and timestamp |
| ReviewClaim | one per review sentence that mentions an attribute; stores source review, timestamp, product version and extraction confidence f |
| Attribute | 16 appliance attributes (noise, leaks, durability, fit, ...) from a lexicon in `trustrag/kg.py` |
| Issue | leaking, stopped working, wrong fit, excessive noise, defective on arrival, poor cooling |
| UsageContext | apartment, RV/camping, office, kitchen, family, garage/outdoor |

Edges: HAS_VERSION, HAS_ATTRIBUTE, HAS_CLAIM, MENTIONS_PRODUCT, REPORTS_ISSUE, SUPPORTS, CONTRADICTS,
OCCURS_UNDER_CONTEXT. The graph is stored with NetworkX (`data/kg.pkl`); `--neo4j` exports the same graph as Cypher.

Extraction confidence f = min(1, 0.55 + 0.15 × lexicon hits) × (1.0 for verified purchases, 0.85 otherwise).
Claim polarity comes from a sentiment word list, falling back to the star rating.

## Send back after Phase 1

- The printout of `build_kg.py` (node and edge counts)
- The printout of `sysinfo.py`
- Any error message, copied in full

## Testing without the real data

`tests/make_sample_data.py` writes a tiny fake dataset only for checking that the code runs.
Never report numbers from it.
