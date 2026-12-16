"""TrustRAG Lite demo.   Run:  streamlit run app.py

Live mode   : asks Ollama + the pipelines for any query you type (needs Ollama running).
Replay mode : shows saved answers from results/<run>/ (works on any laptop, no model needed).
"""
import glob
import json
import os
from datetime import datetime, timezone

import streamlit as st

from trustrag.config import ROOT, data_path, load_config
from trustrag.models import check_ollama

st.set_page_config(page_title="TrustRAG Lite", page_icon="🛒", layout="wide")

BADGE = {"supported": ("#1a7f37", "Supported"), "partially supported": ("#9a6700", "Partially supported"),
         "contradicted": ("#cf222e", "Contradicted"), "unsupported": ("#6e7781", "Unsupported"),
         None: ("#6e7781", "Not verified")}


@st.cache_resource(show_spinner="Loading models, knowledge graph and indexes ...")
def get_engine():
    from trustrag.models import load_models
    from trustrag.pipeline import Engine, build_trustrag_graph
    cfg = load_config()
    emb, nli, llm = load_models(cfg)
    eng = Engine(cfg, emb, nli, llm)
    return eng, build_trustrag_graph(eng)


@st.cache_data
def load_runs():
    runs = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "*"))):
        res = {}
        for sysname in ("standard_rag", "trustrag"):
            p = os.path.join(d, f"{sysname}.jsonl")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        res.setdefault(r["query_id"], {})[sysname] = r
        if res:
            runs[os.path.basename(d)] = res
    return runs


def badge(label):
    color, text = BADGE.get(label, BADGE[None])
    return (f"<span style='background:{color};color:white;padding:2px 8px;border-radius:10px;"
            f"font-size:0.75rem;white-space:nowrap'>{text}</span>")


def date_of(ts):
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d") if ts else "product listing"


def show_standard(r):
    st.markdown("#### Standard RAG")
    st.caption("Vector search over reviews, then the LLM answers. No knowledge graph, no verification.")
    st.markdown(r["response"])
    with st.expander(f"Retrieved reviews ({len(r['evidence'])})"):
        for e in r["evidence"]:
            st.markdown(f"**{e['eid']}** · {e['product']} · {date_of(e.get('timestamp'))}")
            st.caption(e["text"][:400])
    st.caption(f"Time: {r['latency_s']} s")


def show_trustrag(r):
    st.markdown("#### TrustRAG")
    st.caption("Knowledge graph + agents. Every sentence is checked against review evidence and given a confidence κ.")
    for n, p in enumerate(r["products"], 1):
        with st.container(border=True):
            k = p.get("kappa_product")
            head, conf = st.columns([4, 1])
            price = f" · ${p['price']:.2f}" if p.get("price") else ""
            head.markdown(f"**{n}. {p['title'][:110]}**  \n⭐ {p.get('rating')}{price}")
            if k is not None:
                conf.metric("Confidence κ", f"{k:.2f}")
                conf.progress(min(max(k, 0.0), 1.0))
            for s in p.get("sentences", []):
                if s.get("dropped"):
                    continue
                kap = f" · κ = {s['kappa']:.2f}" if s.get("kappa") is not None else ""
                st.markdown(f"{s['text']} {badge(s.get('label'))}<span style='font-size:0.75rem;color:#6e7781'>{kap}</span>",
                            unsafe_allow_html=True)
            dropped = [s for s in p.get("sentences", []) if s.get("dropped")]
            with st.expander(f"Claims checked by the Verifier ({len(p['claims'])}) and evidence"):
                for c in p["claims"]:
                    kap = f"κ = {c['kappa']:.2f} · " if c.get("kappa") is not None else ""
                    st.markdown(f"**{c['text']}** {badge(c.get('label'))}", unsafe_allow_html=True)
                    if c.get("rho") is not None:
                        st.caption(f"{kap}ρ = {c['rho']} · v = {c['v']} · δ = {c['delta']} · m = {c['m']} · z = {c['z']}")
                    for e in c.get("evidence", [])[:4]:
                        mark = "✅" if e.get("p_entail", 0) >= 0.5 else ("❌" if e.get("p_contra", 0) >= 0.5 else "•")
                        st.caption(f"{mark} [{e['eid']}, {date_of(e.get('timestamp'))}, w = {e['w']}] {e['text'][:300]}")
                if dropped:
                    st.markdown("**Sentences removed by the Verifier**")
                    for s in dropped:
                        st.markdown(f"~~{s['text']}~~ {badge(s.get('label'))}", unsafe_allow_html=True)
    t = r.get("timings", {})
    if t:
        st.caption("Agent times (s): " + " · ".join(f"{k} {v}" for k, v in t.items()) + f" · total {r['latency_s']}")


# ------------------------------------------------------------------ layout
cfg = load_config()
st.title("🛒 TrustRAG Lite")
st.markdown("Explainable product recommendation with a knowledge graph, multi-agent verification and calibrated "
            f"confidence · Amazon Reviews 2023, **{cfg['category']}**")

runs = load_runs()
preview = cfg["models"].get("llm_preview", False)
live_ok, _ = check_ollama(cfg) if cfg["models"]["backend"] == "real" and not preview else (True, None)
if preview:
    st.warning("UI preview mode: no language model is used. Retrieval, the knowledge graph and verification are real, "
               "but the answer text is just the evidence and facts listed. Never use these answers as results.")
modes = (["Live"] if live_ok else []) + (["Replay saved results"] if runs else [])
with st.sidebar:
    st.header("Settings")
    if not modes:
        st.error(f"Ollama ({cfg['models']['llm']}) is not reachable and there are no saved results yet. "
                 "Start Ollama or run scripts/run_experiment.py first.")
        st.stop()
    mode = st.radio("Mode", modes)
    if mode == "Live":
        st.caption(f"Model: {cfg['models']['llm']} via Ollama")
        K = st.slider("Evidence units per product (K)", 3, 20, cfg["retrieval"]["K"])
        top = st.slider("Products to recommend", 1, 5, cfg["recommendation"]["top_products"])
        use_kg = st.toggle("Knowledge graph grounding", value=True)
        use_ver = st.toggle("Claim verification", value=True)
        show_std = st.toggle("Compare with Standard RAG", value=True)
    else:
        run = st.selectbox("Saved run", list(runs))
        st.caption("Answers recorded earlier by scripts/run_experiment.py")
    st.divider()
    st.markdown("**Labels**")
    for lab in ["supported", "partially supported", "contradicted", "unsupported"]:
        st.markdown(badge(lab), unsafe_allow_html=True)

tab_demo, tab_kg, tab_about = st.tabs(["Ask", "Knowledge graph", "How it works"])

with tab_demo:
    if mode == "Live":
        examples = ["quiet countertop ice maker for a small apartment",
                    "refrigerator water filter that fits well and does not leak",
                    "compact mini fridge that keeps drinks cold"]
        pick = st.selectbox("Try an example or type your own below", [""] + examples)
        query = st.text_input("What are you shopping for?", value=pick, placeholder="e.g. quiet ice maker under $200")
        if st.button("Recommend", type="primary") and query.strip():
            eng, graph = get_engine()
            eng.cfg["retrieval"]["K"] = K
            eng.cfg["recommendation"]["top_products"] = top
            eng.cfg["ablation"]["use_kg"] = use_kg
            eng.cfg["ablation"]["use_verifier"] = use_ver
            from trustrag.pipeline import trustrag
            cols = st.columns(2) if show_std else [None, st.container()]
            if show_std:
                with cols[0], st.spinner("Standard RAG ..."):
                    show_standard(eng.standard_rag(query))
            with cols[1], st.spinner("TrustRAG agents working ..."):
                show_trustrag(trustrag(eng, graph, query))
    else:
        res = runs[run]
        qid = st.selectbox("Query", list(res), format_func=lambda q: f"{q} · {next(iter(res[q].values()))['query']}")
        pair = res[qid]
        c1, c2 = st.columns(2)
        with c1:
            if "standard_rag" in pair:
                show_standard(pair["standard_rag"])
        with c2:
            if "trustrag" in pair:
                show_trustrag(pair["trustrag"])

with tab_kg:
    p = data_path(cfg, "kg_stats.json")
    if os.path.exists(p):
        with open(p) as f:
            stats = json.load(f)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Products", f"{stats['products']:,}")
        c2.metric("Reviews", f"{stats['reviews']:,}")
        c3.metric("Review claims", f"{stats['nodes'].get('ReviewClaim', 0):,}")
        c4.metric("Evidence units", f"{stats['evidence_units']:,}")
        a, b = st.columns(2)
        a.markdown("**Nodes**")
        a.table({"type": list(stats["nodes"]), "count": list(stats["nodes"].values())})
        b.markdown("**Edges**")
        b.table({"type": list(stats["edges"]), "count": list(stats["edges"].values())})
    fig = os.path.join(ROOT, "figures", "fig2_kg_schema.png")
    if os.path.exists(fig):
        st.image(fig, caption="Fig. 2. Schema of the product knowledge graph")

with tab_about:
    st.markdown("""
**Group 1, Standard RAG:** the 10 reviews most similar to the query are given to the LLM, which recommends products.

**Group 2, TrustRAG:**
1. **Planner** finds the attributes the shopper cares about and any price limit.
2. **Retriever** scores evidence with s(e|q) = α·s_dense + β·s_lex + γ·s_graph (Eq. 1) and weights it with
   w_e = σ(s)·f_e·t_e (Eq. 2).
3. **Attribute Analyst** measures each product's quality on those attributes from the weighted evidence.
4. **Verifier** checks every claim against the evidence with an NLI model: support ratio ρ (Eq. 3) and raw score z (Eq. 4).
5. **Calibration** turns z into the confidence κ = g(z) with isotonic regression (Eq. 5).
6. **Synthesizer** explains each product from verified claims only; sentences that fail verification are removed.
""")
