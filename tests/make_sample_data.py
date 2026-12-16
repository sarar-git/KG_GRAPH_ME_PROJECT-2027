"""Writes a tiny FAKE dataset in Amazon Reviews 2023 format, only to smoke-test the code.
Never use it for paper results. Usage: python tests/make_sample_data.py <data_dir> <category>"""
import gzip, json, os, random, sys

d, cat = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(d, "raw"), exist_ok=True)
random.seed(0)
kinds = ["Countertop Ice Maker", "Refrigerator Water Filter", "Portable Washing Machine", "Compact Mini Fridge"]
good = ["It is very quiet and makes ice fast.", "The filter fits perfectly and the water tastes clean.",
        "Easy to install, took five minutes.", "Still works great after two years, very durable.",
        "Keeps drinks cold and the temperature is stable."]
bad = ["It started to leak after a month.", "Way too loud, the noise kept me awake.",
       "Did not fit my fridge model.", "Stopped working after three months.", "Cheaply made plastic, flimsy door."]
with gzip.open(os.path.join(d, "raw", f"meta_{cat}.jsonl.gz"), "wt") as m, \
     gzip.open(os.path.join(d, "raw", f"{cat}.jsonl.gz"), "wt") as r:
    for i in range(12):
        pa = f"B0TEST{i:04d}"
        m.write(json.dumps({"parent_asin": pa, "title": f"Brand{i} {kinds[i % 4]}", "rating_number": 30,
                            "average_rating": 4.0, "price": f"${50 + 10 * i}", "features": ["Quiet operation", "Easy installation"],
                            "description": [], "details": {}, "categories": []}) + "\n")
        for j in range(20):
            s = random.sample(good if (i + j) % 3 else bad, 2)
            r.write(json.dumps({"parent_asin": pa, "asin": pa, "user_id": f"U{i}{j}", "rating": 5 if (i + j) % 3 else 2,
                                "text": " ".join(s) + " Overall this product is what I expected.", "title": "t",
                                "timestamp": 1600000000000 + j * 10**9, "verified_purchase": True}) + "\n")
