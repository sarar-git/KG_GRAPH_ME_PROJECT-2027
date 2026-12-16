"""Product knowledge graph G = (V, E) with provenance.

Node types : Product, ProductVersion, Attribute, Review, ReviewClaim, Issue, UsageContext
Edge types : HAS_VERSION, HAS_ATTRIBUTE, HAS_CLAIM, MENTIONS_PRODUCT, REPORTS_ISSUE, SUPPORTS, CONTRADICTS,
             OCCURS_UNDER_CONTEXT
Every ReviewClaim stores: source review, timestamp, product version and extraction confidence f.
"""
import json
import pickle
import re

import networkx as nx

from .config import data_path

# Attribute lexicon for appliances. Edit freely; it is also used by the planner to read queries.
ATTRIBUTES = {
    "noise": ["quiet", "noise", "noisy", "loud", "silent", "hum", "rattle", "whisper"],
    "speed": ["fast", "quick", "quickly", "slow", "minutes", "speed", "takes forever"],
    "capacity": ["capacity", "size", "small", "large", "big", "compact", "space", "fits a lot", "holds"],
    "fit_compatibility": ["fit", "fits", "fitted", "compatible", "compatibility", "match", "oem", "genuine", "model number"],
    "leaks": ["leak", "leaks", "leaking", "leaked", "drip", "dripping", "water everywhere"],
    "durability": ["durable", "lasted", "lasting", "broke", "broken", "stopped working", "died", "months", "years", "sturdy", "flimsy", "quit"],
    "installation": ["install", "installation", "installed", "setup", "set up", "easy to put", "instructions"],
    "cooling_temperature": ["cold", "cool", "cooling", "temperature", "freeze", "freezer", "frost", "warm", "heat", "hot"],
    "water_filtration": ["filter", "taste", "tastes", "odor", "smell", "clean water", "filtration", "chlorine"],
    "cleaning_performance": ["clean", "cleans", "cleaning", "spotless", "residue", "dirty", "stains"],
    "ease_of_use": ["easy to use", "simple", "convenient", "controls", "user friendly", "buttons", "display"],
    "value_price": ["price", "value", "worth", "cheap", "expensive", "money", "affordable", "deal"],
    "build_quality": ["quality", "plastic", "metal", "well made", "build", "construction", "cheaply made"],
    "ice_production": ["ice", "cubes", "ice maker", "bullet ice", "nugget"],
    "energy_power": ["power", "energy", "electric", "watts", "breaker", "outlet"],
    "customer_service": ["customer service", "warranty", "seller", "support", "refund", "replacement"],
}
ISSUES = {
    "leaking": ["leak", "leaks", "leaking", "leaked", "dripping"],
    "stopped_working": ["stopped working", "quit working", "died", "dead", "won't turn on", "doesn't work", "does not work"],
    "wrong_fit": ["did not fit", "didn't fit", "doesn't fit", "does not fit", "wrong size", "not compatible"],
    "excessive_noise": ["too loud", "very loud", "so loud", "noisy", "rattles"],
    "defective_on_arrival": ["defective", "arrived broken", "damaged", "doa", "cracked"],
    "poor_cooling": ["not cold", "doesn't cool", "does not cool", "warm inside"],
}
CONTEXTS = {
    "apartment": ["apartment", "dorm", "studio"], "rv_camping": ["rv", "camper", "camping", "boat"],
    "office": ["office", "work"], "kitchen": ["kitchen", "countertop", "counter"],
    "family": ["family", "kids", "household"], "outdoor_garage": ["garage", "outdoor", "patio", "basement"],
}
POS = {"great", "good", "excellent", "love", "loves", "perfect", "quiet", "easy", "works", "worked", "well", "nice",
       "fast", "sturdy", "durable", "recommend", "happy", "best", "clean", "fits", "fit", "cold", "solid", "awesome",
       "reliable", "amazing", "satisfied"}
NEG = {"not", "no", "never", "poor", "bad", "loud", "noisy", "leak", "leaks", "leaked", "broke", "broken", "stopped",
       "defective", "terrible", "worst", "fail", "failed", "flimsy", "doesn't", "didn't", "won't", "disappointed",
       "returned", "junk", "waste", "problem", "issue", "cheaply", "warm", "slow"}


def _has(text, kw):
    return re.search(r"(?<![a-z])" + re.escape(kw) + r"(?![a-z])", text) is not None


def match_attributes(text):
    t = text.lower()
    hits = {a: sum(_has(t, k) for k in kws) for a, kws in ATTRIBUTES.items()}
    return {a: h for a, h in hits.items() if h}


def polarity(sentence, rating):
    w = re.findall(r"[a-z']+", sentence.lower())
    score = sum(x in POS for x in w) - 1.5 * sum(x in NEG for x in w)
    if score == 0 and rating is not None:
        score = (rating - 3) / 2
    return 1 if score > 0 else (-1 if score < 0 else 0)


def split_sentences(text):
    text = re.sub(r"<br\s*/?>", " ", text or "")
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip().split()) >= 4]


def extract_claims(review):
    """Heuristic extraction: one ReviewClaim per sentence that mentions an attribute.
    f (extraction confidence) grows with lexicon hits and is lower for unverified purchases."""
    out = []
    for k, sent in enumerate(split_sentences(review["text"])):
        attrs = match_attributes(sent)
        if not attrs:
            continue
        attr = max(attrs, key=attrs.get)
        pol = polarity(sent, review.get("rating"))
        f = min(1.0, 0.55 + 0.15 * attrs[attr]) * (1.0 if review.get("verified_purchase") else 0.85)
        low = sent.lower()
        out.append({
            "claim_id": f"{review['review_id']}-C{k}", "text": sent, "attribute": attr, "polarity": pol,
            "f": round(f, 3), "issues": [i for i, kws in ISSUES.items() if any(_has(low, x) for x in kws)],
            "contexts": [c for c, kws in CONTEXTS.items() if any(_has(low, x) for x in kws)],
        })
    return out


def build_kg(cfg, products, reviews):
    G = nx.MultiDiGraph()
    units = []  # evidence units = ReviewClaims + metadata features
    for p in products:
        pid = f"P:{p['parent_asin']}"
        G.add_node(pid, type="Product", title=p["title"], price=p.get("price"), rating=p.get("average_rating"))
        for j, feat in enumerate(p.get("features", [])[:8]):
            attrs = match_attributes(feat)
            attr = max(attrs, key=attrs.get) if attrs else None
            units.append({"unit_id": f"M:{p['parent_asin']}:{j}", "parent_asin": p["parent_asin"], "text": feat[:400],
                          "attribute": attr, "polarity": 0, "f": 1.0, "source": "metadata", "review_id": None,
                          "timestamp": None, "version": p["parent_asin"], "rating": None})
            if attr:
                G.add_edge(pid, f"A:{attr}", type="HAS_ATTRIBUTE")
    for a in ATTRIBUTES:
        G.add_node(f"A:{a}", type="Attribute", name=a)
    for i in ISSUES:
        G.add_node(f"I:{i}", type="Issue", name=i)
    for c in CONTEXTS:
        G.add_node(f"U:{c}", type="UsageContext", name=c)

    for r in reviews:
        pid, vid, rid = f"P:{r['parent_asin']}", f"V:{r.get('asin') or r['parent_asin']}", f"R:{r['review_id']}"
        G.add_node(vid, type="ProductVersion", asin=r.get("asin"))
        G.add_edge(pid, vid, type="HAS_VERSION")
        G.add_node(rid, type="Review", rating=r.get("rating"), timestamp=r.get("timestamp"))
        G.add_edge(rid, vid, type="MENTIONS_PRODUCT")
        for c in extract_claims(r):
            cid = f"C:{c['claim_id']}"
            G.add_node(cid, type="ReviewClaim", text=c["text"], source_review=r["review_id"],
                       timestamp=r.get("timestamp"), product_version=r.get("asin"), f=c["f"], polarity=c["polarity"])
            G.add_edge(rid, cid, type="HAS_CLAIM")
            G.add_edge(pid, f"A:{c['attribute']}", type="HAS_ATTRIBUTE")
            G.add_edge(cid, f"A:{c['attribute']}", type="CONTRADICTS" if c["polarity"] < 0 else "SUPPORTS")
            for iss in c["issues"]:
                G.add_edge(rid, f"I:{iss}", type="REPORTS_ISSUE")
            for ctx in c["contexts"]:
                G.add_edge(cid, f"U:{ctx}", type="OCCURS_UNDER_CONTEXT")
            units.append({"unit_id": c["claim_id"], "parent_asin": r["parent_asin"], "text": c["text"],
                          "attribute": c["attribute"], "polarity": c["polarity"], "f": c["f"], "source": "review",
                          "review_id": r["review_id"], "timestamp": r.get("timestamp"),
                          "version": r.get("asin"), "rating": r.get("rating"), "issues": c["issues"]})
    with open(data_path(cfg, "kg.pkl"), "wb") as f:
        pickle.dump(G, f)
    with open(data_path(cfg, "evidence_units.jsonl"), "w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    return G, units


def load_kg(cfg):
    with open(data_path(cfg, "kg.pkl"), "rb") as f:
        return pickle.load(f)


def kg_stats(G):
    from collections import Counter
    return {"nodes": dict(Counter(d["type"] for _, d in G.nodes(data=True))),
            "edges": dict(Counter(d["type"] for _, _, d in G.edges(data=True)))}


def export_neo4j_cypher(G, path, limit=None):
    """Writes a Cypher script you can paste into Neo4j Browser to load the same graph (optional)."""
    def esc(v):
        return json.dumps(v if v is None or isinstance(v, (int, float)) else str(v))
    with open(path, "w", encoding="utf-8") as f:
        for n, (node, d) in enumerate(G.nodes(data=True)):
            if limit and n > limit:
                break
            props = ", ".join(f"{k}: {esc(v)}" for k, v in d.items() if k != "type" and v is not None)
            f.write(f"MERGE (n:{d['type']} {{id: {esc(node)}}}) SET n += {{{props}}};\n" if props else
                    f"MERGE (n:{d['type']} {{id: {esc(node)}}});\n")
        for u, v, d in G.edges(data=True):
            f.write(f"MATCH (a {{id: {esc(u)}}}), (b {{id: {esc(v)}}}) MERGE (a)-[:{d['type']}]->(b);\n")
