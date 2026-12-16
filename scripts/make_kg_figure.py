"""Draws Fig. 2 (KG schema) and a small sample subgraph for one product. Output: figures/"""
import _path  # noqa
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from trustrag.config import ROOT, load_config
from trustrag.kg import load_kg

out = os.path.join(ROOT, "figures"); os.makedirs(out, exist_ok=True)

# Fig. 2: schema
edges = [("Product", "ProductVersion", "HAS_VERSION"), ("Product", "Attribute", "HAS_ATTRIBUTE"),
         ("Review", "ProductVersion", "MENTIONS_PRODUCT"), ("Review", "ReviewClaim", "HAS_CLAIM"),
         ("Review", "Issue", "REPORTS_ISSUE"), ("ReviewClaim", "Attribute", "SUPPORTS / CONTRADICTS"),
         ("ReviewClaim", "UsageContext", "OCCURS_UNDER_CONTEXT")]
pos = {"Product": (0.42, 0.88), "ProductVersion": (0.42, 0.52), "Attribute": (0.85, 0.88), "Review": (0.1, 0.52),
       "ReviewClaim": (0.58, 0.16), "Issue": (0.1, 0.16), "UsageContext": (0.9, 0.16)}
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
boxes = {n: ax.text(x, y, n, ha="center", va="center", fontsize=11,
                    bbox=dict(boxstyle="round,pad=0.5", fc="#dbe8f7", ec="#2a5d9f")) for n, (x, y) in pos.items()}
fig.canvas.draw()
for a, b, l in edges:
    ax.annotate("", xy=pos[b], xytext=pos[a], arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.2, mutation_scale=16,
                patchA=boxes[a].get_bbox_patch(), patchB=boxes[b].get_bbox_patch(), shrinkA=2, shrinkB=2))
    mx, my = (pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2
    if pos[a][1] == pos[b][1]:
        my += 0.045  # horizontal edge: label above the line
    ax.text(mx, my, l, ha="center", va="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=1))
ax.set_title("Schema of the TrustRAG product knowledge graph\n(every ReviewClaim stores source review, timestamp, "
             "product version and extraction confidence f)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(out, "fig2_kg_schema.png"), dpi=300)
print("figures/fig2_kg_schema.png")

if "--sample" in sys.argv:
    G = load_kg(load_config())
    prod = next(n for n, d in G.nodes(data=True) if d["type"] == "Product")
    keep = {prod} | set(G.successors(prod))
    for v in [n for n in keep if n.startswith("V:")]:
        for r in list(G.predecessors(v))[:3]:
            keep.add(r); keep |= set(list(G.successors(r))[:4])
    H = G.subgraph(keep)
    plt.figure(figsize=(10, 7))
    colors = {"Product": "#f4a261", "ProductVersion": "#e9c46a", "Attribute": "#2a9d8f", "Review": "#8ab17d",
              "ReviewClaim": "#a8dadc", "Issue": "#e76f51", "UsageContext": "#b5838d"}
    nx.draw(H, nx.spring_layout(H, seed=1), node_size=300, node_color=[colors[H.nodes[n]["type"]] for n in H],
            with_labels=False, arrows=True)
    plt.title(G.nodes[prod]["title"][:80]); plt.savefig(os.path.join(out, "kg_sample_subgraph.png"), dpi=200)
    print("figures/kg_sample_subgraph.png")
