"""Download and sample one Amazon Reviews 2023 category (McAuley Lab, https://amazon-reviews-2023.github.io)."""
import gzip
import json
import os
from collections import defaultdict

import requests

from .config import data_path

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"[data] already downloaded: {dest}")
        return dest
    print(f"[data] downloading {url}")
    tmp = dest + ".part"
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="")
    print()
    os.replace(tmp, dest)
    return dest


def _lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _text(x):
    if isinstance(x, list):
        return " ".join(str(i) for i in x)
    return str(x or "")


def prepare(cfg):
    cat = cfg["category"]
    s = cfg["sampling"]
    meta_gz = download(f"{BASE}/meta_categories/meta_{cat}.jsonl.gz", data_path(cfg, "raw", f"meta_{cat}.jsonl.gz"))
    rev_gz = download(f"{BASE}/review_categories/{cat}.jsonl.gz", data_path(cfg, "raw", f"{cat}.jsonl.gz"))

    # 1) candidate products: complete title, enough ratings
    meta = {}
    for m in _lines(meta_gz):
        if not m.get("title") or (m.get("rating_number") or 0) < s["min_reviews"]:
            continue
        meta[m["parent_asin"]] = m
    ranked = sorted(meta, key=lambda a: -(meta[a].get("rating_number") or 0))
    keep = set(ranked[: s["max_products"] * 3])
    print(f"[data] {len(meta)} products pass the metadata filter; {len(keep)} candidates kept")

    # 2) stream reviews for the candidates
    reviews = defaultdict(list)
    seen = set()
    for i, r in enumerate(_lines(rev_gz)):
        if i >= s["max_review_lines"]:
            break
        if i % 200000 == 0 and i:
            print(f"  scanned {i} review lines")
        pa = r.get("parent_asin")
        if pa not in keep or len(reviews[pa]) >= s["max_reviews_per_product"]:
            continue
        text = (r.get("text") or "").strip()
        key = (pa, r.get("user_id"), text[:80])
        if len(text) < 30 or key in seen:
            continue
        seen.add(key)
        reviews[pa].append(r)

    # 3) final product set
    final = [a for a in ranked if a in keep and len(reviews[a]) >= s["min_reviews"]][: s["max_products"]]
    print(f"[data] final sample: {len(final)} products, {sum(len(reviews[a]) for a in final)} reviews")

    with open(data_path(cfg, "products.jsonl"), "w", encoding="utf-8") as f:
        for a in final:
            m = meta[a]
            f.write(json.dumps({
                "parent_asin": a, "title": m["title"], "store": m.get("store"), "price": _price(m.get("price")),
                "average_rating": m.get("average_rating"), "rating_number": m.get("rating_number"),
                "features": m.get("features") or [], "description": _text(m.get("description"))[:1500],
                "details": m.get("details") or {}, "categories": m.get("categories") or [],
            }) + "\n")
    rid = 0
    with open(data_path(cfg, "reviews.jsonl"), "w", encoding="utf-8") as f:
        for a in final:
            for r in reviews[a]:
                rid += 1
                f.write(json.dumps({
                    "review_id": f"R{rid:06d}", "parent_asin": a, "asin": r.get("asin"), "rating": r.get("rating"),
                    "title": r.get("title"), "text": r.get("text"), "timestamp": r.get("timestamp"),
                    "verified_purchase": r.get("verified_purchase"), "helpful_vote": r.get("helpful_vote", 0),
                }) + "\n")
    return len(final), rid


def _price(p):
    try:
        return float(str(p).replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return None


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
