"""Group 1: Standard RAG.  Group 2: TrustRAG (Planner -> Retriever -> Attribute Analyst -> Verifier ->
Calibration -> Synthesizer), wired as a LangGraph workflow. Equations refer to the paper's Section III.
"""
import json
import math
import os
import pickle
import re
import time
from typing import Any, TypedDict

import numpy as np

from .config import data_path
from .data import load_jsonl
from .index import load_index, tokenize
from .kg import ATTRIBUTES, ISSUES, match_attributes, split_sentences


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


# Claim templates: (positive phrasing, negative phrasing) per attribute, used by the Attribute Analyst.
ATTR_TEXT = {
    "noise": ("It runs quietly.", "It is noisy when running."),
    "speed": ("It works quickly.", "It is slow."),
    "capacity": ("Its size and capacity suit buyers' needs.", "It is too small for some buyers."),
    "fit_compatibility": ("It fits the intended models well.", "It does not fit some models."),
    "leaks": ("It does not leak.", "It leaks water."),
    "durability": ("It is durable and keeps working over time.", "It stops working after a short time."),
    "installation": ("It is easy to install.", "It is difficult to install."),
    "cooling_temperature": ("It keeps things cold.", "It does not cool well."),
    "water_filtration": ("The filtered water tastes clean.", "The filtered water tastes bad."),
    "cleaning_performance": ("It cleans well.", "It does not clean well."),
    "ease_of_use": ("It is easy to use.", "It is hard to use."),
    "value_price": ("It is good value for the price.", "It is poor value for the price."),
    "build_quality": ("It is well built.", "It feels cheaply made."),
    "ice_production": ("It makes ice well.", "It has trouble making ice."),
    "energy_power": ("Its power use is reasonable.", "It has power problems."),
    "customer_service": ("The seller's support is helpful.", "The seller's support is unhelpful."),
}
ISSUE_TEXT = {
    "leaking": "Some reviewers report that it leaks.",
    "stopped_working": "Some reviewers report that it stopped working.",
    "wrong_fit": "Some reviewers report that it did not fit.",
    "excessive_noise": "Some reviewers report that it is too loud.",
    "defective_on_arrival": "Some reviewers report that it arrived defective.",
    "poor_cooling": "Some reviewers report that it does not cool well.",
}
LABELS = ["supported", "partially supported", "contradicted", "unsupported"]


class Engine:
    """Loads data, indexes and models once; used by the experiment runner and the demo."""

    def __init__(self, cfg, emb, nli, llm):
        self.cfg, self.emb, self.nli, self.llm = cfg, emb, nli, llm
        self.products = load_jsonl(data_path(cfg, "products.jsonl"))
        self.units = load_jsonl(data_path(cfg, "evidence_units.jsonl"))
        self.ix = load_index(cfg, self.units, self.products)
        self.pmap = {p["parent_asin"]: p for p in self.products}
        ts = [u["timestamp"] for u in self.units if u.get("timestamp")]
        self.t_max = max(ts) if ts else 0
        self.attr_names = list(ATTRIBUTES)
        self.attr_vecs = emb.encode([a.replace("_", " ") + ": " + ", ".join(k[:4]) for a, k in ATTRIBUTES.items()])
        self.review_text = {}
        for r in load_jsonl(data_path(cfg, "reviews.jsonl")):
            self.review_text[r["review_id"]] = r
        self.theta = cfg["verification"]["theta"]
        self.iso = None
        cal = data_path(cfg, "calibration.pkl")
        if os.path.exists(cal):
            with open(cal, "rb") as f:
                c = pickle.load(f)
            self.theta, self.iso = c["theta"], c["isotonic"]

    # ------------------------------------------------------------ shared helpers
    def short_title(self, pa, n=9):
        return " ".join(self.pmap[pa]["title"].split()[:n])

    def t_factor(self, u):
        """t_e: recency factor (half-life in years); metadata units get 1."""
        if not u.get("timestamp") or not self.t_max:
            return 1.0
        age_years = (self.t_max - u["timestamp"]) / (1000 * 3600 * 24 * 365)
        return 0.5 + 0.5 * 0.5 ** (age_years / self.cfg["retrieval"]["recency_half_life_years"])

    def chat(self, system, user):
        t0 = time.time()
        out = self.llm.chat(system, user)
        return out, time.time() - t0

    # ------------------------------------------------------------ Group 1: Standard RAG
    def standard_rag(self, query):
        t0 = time.time()
        K = self.cfg["retrieval"]["standard_rag_K"]
        q = self.emb.encode([query])[0]
        hits = self.ix.dense_units(q, K * 6)
        seen, evidence = set(), []
        for i, s in hits:
            u = self.units[i]
            key = u["review_id"] or u["unit_id"]
            if key in seen:
                continue
            seen.add(key)
            text = self.review_text[u["review_id"]]["text"] if u["review_id"] else u["text"]
            evidence.append({"eid": u["review_id"] or u["unit_id"], "parent_asin": u["parent_asin"],
                             "product": self.short_title(u["parent_asin"], 14), "text": text[:700],
                             "timestamp": u.get("timestamp"), "score": round(s, 4)})
            if len(evidence) >= K:
                break
        ctx = "\n".join(f"- [{e['eid']}] Product: {e['product']} | Review: {e['text']}" for e in evidence)
        system = "You are a shopping assistant. Recommend products using the customer reviews provided."
        user = (f"Shopping need: {query}\n\nCustomer reviews:\n{ctx}\n\n"
                "Recommend up to 3 products for this need. For each product, give its name and explain why it fits.")
        answer, llm_s = self.chat(system, user)
        return {"system": "standard_rag", "query": query, "response": answer, "evidence": evidence,
                "products": [], "latency_s": round(time.time() - t0, 2), "llm_s": round(llm_s, 2)}

    # ------------------------------------------------------------ Group 2: TrustRAG agents
    def planner(self, query):
        attrs = match_attributes(query)
        if not attrs:  # fall back to the two closest attributes by embedding similarity
            sims = self.attr_vecs @ self.emb.encode([query])[0]
            attrs = {self.attr_names[i]: 1 for i in np.argsort(-sims)[:2]}
        m = re.search(r"(?:under|below|less than|<)\s*\$?\s*(\d+)", query.lower())
        u = {a: 1.0 / len(attrs) for a in attrs}  # attribute weights u_a
        return {"attributes": u, "max_price": float(m.group(1)) if m else None,
                "sub_queries": [f"{query} {a.replace('_', ' ')}" for a in attrs]}

    def retriever(self, query, plan):
        r = self.cfg["retrieval"]
        use_kg = self.cfg["ablation"]["use_kg"]
        qv = self.emb.encode([query])[0]
        # candidate products: dense similarity of query to product profile + BM25 on product text
        pd_ = self.ix.prod_vecs @ qv
        pl = np.array(self.ix.bm25_prod.get_scores(tokenize(query)))
        pl = pl / pl.max() if pl.max() > 0 else pl
        pscore = 0.7 * pd_ + 0.3 * pl
        order = [self.products[i]["parent_asin"] for i in np.argsort(-pscore)]
        if plan["max_price"]:
            order = [a for a in order if (self.pmap[a].get("price") or 0) <= plan["max_price"]]
        cands = order[: r["candidate_products"]]
        cand_score = {a: float(pscore[self.ix.prod_pos[a]]) for a in cands}

        lex_all = np.array(self.ix.bm25_units.get_scores(tokenize(" ".join([query] + plan["sub_queries"]))))
        idx = [i for a in cands for i in self.ix.by_product.get(a, [])]
        lex = lex_all[idx]
        lex = lex / lex.max() if len(lex) and lex.max() > 0 else lex
        dense = self.ix.unit_vecs[idx] @ qv
        qattrs = set(plan["attributes"])
        per_product = {}
        for j, i in enumerate(idx):
            u = self.units[i]
            # s_graph: proximity in G to the query's product and attribute nodes
            # 1.0 = Product -> HAS_ATTRIBUTE -> query Attribute <- SUPPORTS/CONTRADICTS <- claim; 0.5 = product only
            g = (1.0 if u["attribute"] in qattrs else 0.5) if use_kg else 0.0
            gamma = r["gamma"] if use_kg else 0.0
            s = r["alpha"] * float(dense[j]) + r["beta"] * float(lex[j]) + gamma * g          # Eq. (1)
            w = sigmoid(s) * u["f"] * self.t_factor(u)                                       # Eq. (2)
            per_product.setdefault(u["parent_asin"], []).append(
                {**u, "s": round(s, 4), "s_dense": round(float(dense[j]), 4), "s_lex": round(float(lex[j]), 4),
                 "s_graph": g, "w": round(w, 4)})
        for a in per_product:
            per_product[a].sort(key=lambda e: -e["s"])
        return {"candidates": cands, "cand_score": cand_score, "evidence": per_product}

    def attribute_analyst(self, plan, ret):
        rc = self.cfg["recommendation"]
        use_kg = self.cfg["ablation"]["use_kg"]
        ranked = []
        for a in ret["candidates"]:
            ev = ret["evidence"].get(a, [])
            findings = {}
            for attr in plan["attributes"]:
                units = [e for e in ev if e["attribute"] == attr and e["source"] == "review"] if use_kg else ev[:20]
                W = sum(e["w"] for e in units)
                q = sum(e["w"] * e["polarity"] for e in units) / W if W else 0.0
                findings[attr] = {"q": round(q, 3), "W": round(W, 3), "n": len(units)}
            fit = sum(plan["attributes"][k] * v["q"] for k, v in findings.items())
            rating = self.pmap[a].get("average_rating") or 3
            score = 0.5 * fit + 0.35 * ret["cand_score"][a] + 0.15 * (rating - 3) / 2
            ranked.append((score, a, findings))
        ranked.sort(key=lambda x: -x[0])
        recs = []
        # twice as many products as will be shown: the Verifier keeps the first ones with verified claims
        for score, a, findings in ranked[: 2 * rc["top_products"]]:
            claims = []
            for attr, fnd in sorted(findings.items(), key=lambda kv: -kv[1]["W"]):
                if fnd["n"] == 0:
                    continue
                pos, neg = ATTR_TEXT[attr]
                claims.append({"text": pos if fnd["q"] >= 0 else neg, "attribute": attr})
            if use_kg:
                # add the product's best-evidenced other attributes (Product -> HAS_ATTRIBUTE in the KG)
                other = {}
                for e in ret["evidence"].get(a, []):
                    if e["source"] == "review" and e["attribute"] in ATTR_TEXT and e["attribute"] not in findings:
                        o = other.setdefault(e["attribute"], [0.0, 0.0, 0])
                        o[0] += e["w"]; o[1] += e["w"] * e["polarity"]; o[2] += 1
                for attr, (W, Wq, n) in sorted(other.items(), key=lambda kv: -kv[1][0]):
                    if n >= 2 and len(claims) < rc["claims_per_product"]:
                        pos, neg = ATTR_TEXT[attr]
                        claims.append({"text": pos if Wq >= 0 else neg, "attribute": attr})
            issues = {}
            for e in ret["evidence"].get(a, []):
                for iss in e.get("issues", []) or []:
                    issues[iss] = issues.get(iss, 0) + 1
            for iss, n in sorted(issues.items(), key=lambda kv: -kv[1]):
                if n >= 2:
                    claims.append({"text": ISSUE_TEXT[iss], "attribute": _issue_attr(iss)})
            if not claims:
                claims.append({"text": "Reviewers are generally satisfied with it.", "attribute": None})
            recs.append({"parent_asin": a, "title": self.pmap[a]["title"], "price": self.pmap[a].get("price"),
                         "rating": self.pmap[a].get("average_rating"), "score": round(score, 4),
                         "findings": findings, "claims": claims[: rc["claims_per_product"]]})
        return recs

    def verify_claim(self, claim_text, attribute, evidence):
        """Verifier: splits evidence into E+ and E-, computes rho (Eq. 3), v, delta, m and z (Eq. 4)."""
        v = self.cfg["verification"]
        E = [e for e in evidence if attribute is None or e["attribute"] == attribute][:8] or evidence[:8]
        if not E:
            return {"label": "unsupported", "rho": 0.0, "v": 0.0, "delta": 0.0, "m": 0.0, "z": None,
                    "evidence": [], "E_plus": [], "E_minus": []}
        probs = self.nli.score([(e["text"], claim_text) for e in E])
        eps = v["epsilon"]
        Wall = sum(e["w"] for e in E)
        Ep = [(e, pe) for e, (pe, pc) in zip(E, probs) if pe >= v["tau_s"]]
        Em = [(e, pc) for e, (pe, pc) in zip(E, probs) if pc >= v["tau_c"] and pe < v["tau_s"]]
        Wp, Wm = sum(e["w"] for e, _ in Ep), sum(e["w"] for e, _ in Em)
        rho = Wp / (Wall + eps)                                                    # Eq. (3)
        vi = sum(e["w"] * p for e, p in Ep) / (Wp + eps) if Ep else 0.0           # weighted entailment
        delta = (Wp - Wm) / (Wp + Wm + eps)                                        # agreement, in [-1, 1]
        m = (Wp + Wm) / (Wall + eps)                                               # coverage of decisive evidence
        t = self.theta
        z = sigmoid(t[0] + t[1] * vi + t[2] * rho + t[3] * delta + t[4] * m)       # Eq. (4)
        if Wp == 0 and Wm == 0:
            label = "unsupported"
        elif Wm > Wp:
            label = "contradicted"
        elif rho >= v["supported_rho"] or (Wm == 0 and rho >= v["supported_rho"] / 2):
            label = "supported"
        else:
            label = "partially supported"
        ev = [{"eid": e["review_id"] or e["unit_id"], "unit_id": e["unit_id"], "text": e["text"], "w": e["w"],
               "p_entail": round(pe, 3), "p_contra": round(pc, 3), "timestamp": e.get("timestamp"),
               "version": e.get("version"), "f": e["f"]} for e, (pe, pc) in zip(E, probs)]
        return {"label": label, "rho": round(rho, 4), "v": round(vi, 4), "delta": round(delta, 4), "m": round(m, 4),
                "z": round(z, 4), "evidence": ev, "E_plus": [e["unit_id"] for e, _ in Ep],
                "E_minus": [e["unit_id"] for e, _ in Em]}

    def calibrate(self, z):
        if z is None:
            return 0.0
        if self.iso is not None:
            return round(float(self.iso.predict([z])[0]), 4)                      # Eq. (5): kappa = g(z)
        return round(z, 4)  # before calibrate.py has been run, kappa = z (uncalibrated)

    def synthesizer(self, query, rec, evidence):
        """Writes the explanation from verified claims only, then checks that each sentence it wrote is grounded
        in those verified claims (NLI: premise = verified claims, hypothesis = sentence). A sentence that no
        verified claim entails is dropped. If every sentence is dropped, the verified claims are shown as written."""
        use_ver = self.cfg["ablation"]["use_verifier"]
        keep = [c for c in rec["claims"] if not use_ver or c["label"] in ("supported", "partially supported")]
        if not keep:
            return [], 0.0
        name = self.short_title(rec["parent_asin"], 8)
        facts = "\n".join(f"- {c['text']}" for c in keep)
        system = ("You write short, factual product explanations. Use ONLY the facts given. "
                  "Do not add any other facts, numbers, features or opinions.")
        user = (f"Product: {name}\nVerified facts from customer reviews:\n{facts}\n\n"
                f"Write one short sentence for each fact, in the same order, restating that fact about this product. "
                "Do not add anything else.")
        text, llm_s = self.chat(system, user)
        sents = [x for x in (split_sentences(text) or [text]) if len(x.split()) >= 3]
        if not use_ver:
            return [{"text": x, "dropped": False, "label": None, "kappa": None} for x in sents], llm_s
        tau = self.cfg["verification"]["tau_s"]
        out = []
        for sent in sents:
            # premise for each verified claim: the claim itself; plus all verified claims together
            prem = [f"{name}: {c['text']}" for c in keep] + [f"{name}: " + " ".join(c["text"] for c in keep)]
            probs = self.nli.score([(pr, sent) for pr in prem])
            best = int(np.argmax([pe for pe, _ in probs[:-1]]))
            pe_best, pc_best = probs[best]
            pe_all, pc_all = probs[-1]
            grounded = max(pe_best, pe_all) >= tau and max(pc_best, pc_all) < tau
            c = keep[best]
            r = {"label": c["label"] if grounded else "unsupported", "rho": c.get("rho"), "v": c.get("v"),
                 "delta": c.get("delta"), "m": c.get("m"), "z": c.get("z"),
                 "kappa": c.get("kappa") if grounded else 0.0,
                 "p_entail_facts": round(max(pe_best, pe_all), 3), "grounded_in": c["text"],
                 "evidence_ids": [e["eid"] for e in c.get("evidence", [])[:3]]}
            drop = not grounded and self.cfg["verification"]["drop_unsupported"]
            out.append({"text": sent, "dropped": drop, **r})
        if not any(not x["dropped"] for x in out):
            # nothing the LLM wrote was grounded: fall back to the verified claims themselves
            out += [{"text": c["text"], "dropped": False, "label": c["label"], "rho": c.get("rho"),
                     "v": c.get("v"), "delta": c.get("delta"), "m": c.get("m"), "z": c.get("z"),
                     "kappa": c.get("kappa"), "grounded_in": c["text"], "fallback": True,
                     "evidence_ids": [e["eid"] for e in c.get("evidence", [])[:3]]} for c in keep]
        return out, llm_s


def _issue_attr(iss):
    return {"leaking": "leaks", "stopped_working": "durability", "wrong_fit": "fit_compatibility",
            "excessive_noise": "noise", "defective_on_arrival": "build_quality",
            "poor_cooling": "cooling_temperature"}[iss]


def _slim(r):
    return {k: r[k] for k in ("label", "rho", "v", "delta", "m", "z", "kappa") if k in r} | \
        {"evidence_ids": [e["eid"] for e in r["evidence"]]}


# ---------------------------------------------------------------- LangGraph workflow
class TRState(TypedDict, total=False):
    query: str
    plan: dict
    retrieval: dict
    recs: list
    response: str
    timings: dict
    llm_s: float


def build_trustrag_graph(engine):
    from langgraph.graph import END, StateGraph

    def timed(name, fn):
        def node(state):
            t0 = time.time()
            out = fn(state)
            out["timings"] = {**state.get("timings", {}), name: round(time.time() - t0, 2)}
            return out
        return node

    def planner(s):
        return {"plan": engine.planner(s["query"])}

    def retriever(s):
        return {"retrieval": engine.retriever(s["query"], s["plan"])}

    def analyst(s):
        return {"recs": engine.attribute_analyst(s["plan"], s["retrieval"])}

    def verifier(s):
        recs = s["recs"]
        for rec in recs:
            ev = s["retrieval"]["evidence"].get(rec["parent_asin"], [])
            for c in rec["claims"]:
                if engine.cfg["ablation"]["use_verifier"]:
                    c.update(engine.verify_claim(c["text"], c["attribute"], ev))
                else:
                    c.update({"label": None, "z": None, "evidence": [
                        {"eid": e["review_id"] or e["unit_id"], "text": e["text"], "w": e["w"]} for e in ev[:3]]})
        n = engine.cfg["recommendation"]["top_products"]
        if engine.cfg["ablation"]["use_verifier"]:
            # keep, in rank order, the products that have at least one supported or partially supported claim
            ok = lambda r: any(c["label"] in ("supported", "partially supported") for c in r["claims"])
            recs = ([r for r in recs if ok(r)] + [r for r in recs if not ok(r)])[:n]
        else:
            recs = recs[:n]
        return {"recs": recs}

    def calibration(s):
        recs = s["recs"]
        for rec in recs:
            for c in rec["claims"]:
                c["kappa"] = engine.calibrate(c.get("z")) if c.get("z") is not None else None
        return {"recs": recs}

    def synthesizer(s):
        total = 0.0
        lines = []
        for n, rec in enumerate(s["recs"], 1):
            ev = s["retrieval"]["evidence"].get(rec["parent_asin"], [])
            sents, llm_s = engine.synthesizer(s["query"], rec, ev)
            total += llm_s
            rec["sentences"] = sents
            kept = [x for x in sents if not x["dropped"]]
            ks = [x["kappa"] for x in kept if x.get("kappa") is not None]
            rec["kappa_product"] = round(float(np.mean(ks)), 3) if ks else None
            lines.append(f"{n}. {rec['title']}")
            lines.extend(x["text"] for x in kept)
        return {"recs": s["recs"], "response": "\n".join(lines), "llm_s": round(total, 2)}

    g = StateGraph(TRState)
    for name, fn in [("planner", planner), ("retriever", retriever), ("attribute_analyst", analyst),
                     ("verifier", verifier), ("calibration", calibration), ("synthesizer", synthesizer)]:
        g.add_node(name, timed(name, fn))
    g.set_entry_point("planner")
    g.add_edge("planner", "retriever")
    g.add_edge("retriever", "attribute_analyst")
    g.add_edge("attribute_analyst", "verifier")
    g.add_edge("verifier", "calibration")
    g.add_edge("calibration", "synthesizer")
    g.add_edge("synthesizer", END)
    return g.compile()


def trustrag(engine, graph, query):
    t0 = time.time()
    s = graph.invoke({"query": query, "timings": {}})
    evidence = []
    for rec in s["recs"]:
        for e in s["retrieval"]["evidence"].get(rec["parent_asin"], [])[: engine.cfg["retrieval"]["K"]]:
            evidence.append({"eid": e["review_id"] or e["unit_id"], "unit_id": e["unit_id"],
                             "parent_asin": e["parent_asin"], "product": engine.short_title(e["parent_asin"], 14),
                             "text": e["text"], "attribute": e["attribute"], "w": e["w"], "s": e["s"],
                             "timestamp": e.get("timestamp"), "f": e["f"]})
    return {"system": "trustrag", "query": query, "response": s["response"], "plan": s["plan"],
            "products": s["recs"], "evidence": evidence, "timings": s["timings"],
            "latency_s": round(time.time() - t0, 2), "llm_s": s.get("llm_s", 0.0)}
