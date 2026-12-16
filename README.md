# TrustRAG Lite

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
ollama pull llama3.2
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


# Phase 2: Standard RAG (Group 1) and TrustRAG (Group 2)

Needs Ollama running with the model in `config.yaml` (`llm: llama3.2`). Check with `ollama list`.

```
python scripts/ask.py "quiet ice maker for an apartment"     # one query, both systems, printed in the terminal
python scripts/run_experiment.py --limit 2                   # quick check on 2 queries
python scripts/run_experiment.py                             # all 26 test queries, both groups
python scripts/run_experiment.py --queries queries/dev_queries.csv --run dev   # 10 dev queries for calibration
```

Results go to `results/<run>/standard_rag.jsonl` and `results/<run>/trustrag.jsonl`, one line per query, with the
response, the evidence, every claim's label, rho, v, delta, m, z and kappa, and the time each agent took.
A run can be stopped and restarted; finished queries are skipped.

Ablations (the paper's independent variables):

```
python scripts/run_experiment.py --run no_kg --systems trustrag --set ablation.use_kg=false
python scripts/run_experiment.py --run no_verifier --systems trustrag --set ablation.use_verifier=false
python scripts/run_experiment.py --run k5 --systems trustrag --set retrieval.K=5
```

## How the two groups work

**Group 1, Standard RAG:** embeds the query, takes the 10 most similar reviews from FAISS (no KG, no agents),
and asks the LLM to recommend up to 3 products from them.

**Group 2, TrustRAG** (a LangGraph workflow, `trustrag/pipeline.py`):

1. **Planner** reads the query's attributes (noise, leaks, fit, ...) with weights u_a and any price limit.
2. **Retriever** picks 15 candidate products, then scores every evidence unit of those products with
   Eq. (1) s(e|q) = alpha*s_dense + beta*s_lex + gamma*s_graph (0.5, 0.2, 0.3) and weights it with
   Eq. (2) w_e = sigma(s)*f_e*t_e, where t_e is a recency factor with a 3-year half-life.
   s_graph = 1 when the claim links to a query attribute in the KG, 0.5 when it only links to a candidate product.
3. **Attribute Analyst** computes attribute quality q_pa = sum(w*polarity)/sum(w) per product, ranks the products
   and writes candidate claims for the top 3, including frequent reported issues.
4. **Verifier** runs the NLI model (premise = evidence, hypothesis = claim), splits the evidence into E+ and E-,
   and computes rho (Eq. 3), v, delta, m and z (Eq. 4). Labels: supported, partially supported, contradicted, unsupported.
5. **Calibration** maps z to kappa with isotonic regression g (Eq. 5). Until `calibrate.py` (Phase 4) has been run
   on the dev queries, kappa = z.
6. **Synthesizer** asks the LLM to explain each product from the verified claims only, then re-verifies every
   sentence it wrote and drops sentences labelled contradicted or unsupported.

# Phase 3: the demo

```
streamlit run app.py
```

It opens at http://localhost:8501 with three tabs:

- **Ask:** type a shopping need. Standard RAG is on the left and TrustRAG on the right. Each TrustRAG product card
  shows its overall confidence κ, every sentence with its label (supported, partially supported, contradicted,
  unsupported) and κ, and an expander with the claims the Verifier checked (ρ, v, δ, m, z) and the review
  evidence (review ID, date, weight w). Sentences the Verifier removed are listed there too.
- **Knowledge graph:** node and edge counts and Fig. 2.
- **How it works:** the six agents and Eq. (1) to (5).

The sidebar has two modes:

- **Live** (needs Ollama running): sliders for K and the number of products, and switches for knowledge graph
  grounding, claim verification and the Standard RAG comparison, so you can show the ablations live.
- **Replay saved results** (no model needed): shows the answers stored by `run_experiment.py` in `results/`.
  To present from a laptop without Ollama, copy the `results/` and `data/` folders to it.

To let someone on the same network open it, run `streamlit run app.py --server.address 0.0.0.0` and give them
http://<your-IP>:8501.

# Phase 4: labelling and statistics (the paper's Result section)

1. **Run both groups on the 26 test queries** (Phase 2): `python scripts/run_experiment.py`
2. **Make the labelling workbook:** `python scripts/export_labels.py --run main`
   creates `labels/main_labelling.xlsx`. Responses get shuffled codes (R001, R002, ...) so reviewers cannot tell
   which group wrote them. Every sentence is one atomic claim. The Evidence sheet shows the retrieved evidence
   and the full original review for each response code. The group key is on a hidden sheet.
3. **Two reviewers label every claim independently** in the `reviewer_1` and `reviewer_2` columns:
   S supported, P partially supported, C contradicted, U unsupported, X not a claim (excluded from Ntot).
   Then they discuss the rows where they differ and write the agreed letter in `final_label`.
4. **Analyse:** `python scripts/analyze.py --labels labels/main_labelling.xlsx`
   writes to `analysis/main/`:

| File | Paper item |
| --- | --- |
| kappa.txt | Cohen's kappa for the testing-setup paragraph |
| table1_per_query.csv | Table 1: F and H for every query, both groups |
| table2_group_statistics.csv | Table 2: N, mean, SD, SE mean (and variance) |
| table3_ttest.csv | Table 3: Levene's test and the independent samples t-test |
| spss_input.csv + ttest.sps | open the CSV in SPSS, then run the syntax to reproduce Tables 2 and 3 |
| fig4_mean_faithfulness.png | Fig. 4: mean faithfulness and hallucination rate with 1 SD error bars |
| paired_ttest.txt | supplementary paired t-test (the same queries are in both groups) |
| calibration.txt + fig_reliability.png | ECE, Brier score and reliability diagram of TrustRAG's κ |
| disagreements.csv | claims still needing an agreed final_label |

F = Nsup / Ntot × 100 counts only S; H = Nhal / Ntot × 100 counts C and U; P counts in Ntot only (Eq. 6 and 7).
A response with no claims has no F or H and is left out of the t-test; check the N in Table 2.

**Optional calibration (Eq. 4 and 5):** run the 10 dev queries
(`python scripts/run_experiment.py --queries queries/dev_queries.csv --run dev --systems trustrag`),
export and label them (`export_labels.py --run dev`, one reviewer is enough), then
`python scripts/calibrate.py --labels labels/dev_labelling.xlsx`. This fits θ0 to θ4 and the isotonic map g and saves
`data/calibration.pkl`. Do it BEFORE the main run, or delete `results/main/trustrag.jsonl` and re-run TrustRAG after it.
