"""Vector index (FAISS) and keyword index (BM25) over evidence units and product profiles."""
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .config import data_path

STOP = set("a an the and or of to for in on with is it this that i my was are be as at by from but so very".split())


def tokenize(t):
    return [w for w in re.findall(r"[a-z0-9']+", (t or "").lower()) if w not in STOP]


def product_profile(p):
    return f"{p['title']}. " + " ".join(p.get("features", [])[:5])


class Index:
    def __init__(self, units, products, unit_vecs, prod_vecs):
        self.units, self.products = units, products
        self.unit_vecs, self.prod_vecs = unit_vecs, prod_vecs
        self.uindex = faiss.IndexFlatIP(unit_vecs.shape[1])
        self.uindex.add(unit_vecs)
        self.bm25_units = BM25Okapi([tokenize(u["text"]) for u in units])
        self.bm25_prod = BM25Okapi([tokenize(product_profile(p)) for p in products])
        self.by_product = {}
        for i, u in enumerate(units):
            self.by_product.setdefault(u["parent_asin"], []).append(i)
        self.prod_pos = {p["parent_asin"]: i for i, p in enumerate(products)}

    def dense_units(self, qvec, k):
        s, idx = self.uindex.search(qvec.reshape(1, -1), k)
        return [(int(i), float(x)) for i, x in zip(idx[0], s[0]) if i >= 0]


def build_index(cfg, emb, units, products):
    uv = emb.encode([u["text"] for u in units])
    pv = emb.encode([product_profile(p) for p in products])
    np.save(data_path(cfg, "unit_vecs.npy"), uv)
    np.save(data_path(cfg, "prod_vecs.npy"), pv)
    return Index(units, products, uv, pv)


def load_index(cfg, units, products):
    uv = np.load(data_path(cfg, "unit_vecs.npy"))
    pv = np.load(data_path(cfg, "prod_vecs.npy"))
    return Index(units, products, uv, pv)
