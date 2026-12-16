import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig=plt.figure(figsize=(13,6.6),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.axis('off'); ax.set_xlim(0,13); ax.set_ylim(0,6.6)
def box(x,y,w,h,title,sub,fc,ec):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec=ec,lw=1.4))
    ax.text(x+w/2,y+h-0.2,title,ha='center',va='top',fontsize=10.5,weight='bold')
    ax.text(x+w/2,y+h-0.52,sub,ha='center',va='top',fontsize=8.2,color='#333',linespacing=1.3)
    return (x,y,w,h)
def arr(p,q,**k): ax.annotate('',xy=q,xytext=p,arrowprops=dict(arrowstyle='-|>',lw=1.3,color=k.get('c','#333'),shrinkA=0,shrinkB=0,linestyle=k.get('ls','-')))
# regions
ax.add_patch(FancyBboxPatch((0.2,4.1),12.6,2.3,boxstyle="round,pad=0.02,rounding_size=0.15",fc='#f4f6f9',ec='#9aa7b8',lw=1,ls='--'))
ax.text(0.4,6.28,'Offline (built once)',fontsize=10,weight='bold',color='#4a5b70',va='top')
ax.add_patch(FancyBboxPatch((0.2,0.2),12.6,3.7,boxstyle="round,pad=0.02,rounding_size=0.15",fc='#fbf8f2',ec='#c2ad86',lw=1,ls='--'))
ax.text(0.4,3.78,'Online (per query): LangGraph multi-agent workflow',fontsize=10,weight='bold',color='#7a6234',va='top')
B='#ffffff'
d=box(0.5,4.35,2.6,1.6,'Amazon Reviews 2023','Appliances: 400 products,\n9,990 reviews + metadata',B,'#4a5b70')
c=box(3.7,4.35,2.6,1.6,'Claim extraction','attributes, issues, usage\ncontexts; confidence f,\ntime stamp, version',B,'#4a5b70')
kg=box(6.9,4.35,2.7,1.6,'Product knowledge graph','7 node types, 8 edge types\n(NetworkX; Cypher export\nfor Neo4j)',B,'#4a5b70')
ix=box(10.1,4.35,2.5,1.6,'Vector + lexical index','MiniLM embeddings,\nFAISS + BM25\nover evidence units',B,'#4a5b70')
arr((3.1,5.15),(3.7,5.15)); arr((6.3,5.15),(6.9,5.15)); arr((9.6,5.15),(10.1,5.15))
y=1.55;h=1.55;w=1.56;g=0.2;x0=0.5
names=[('Query q','shopping need\n(e.g. "quiet\nice maker")','#fff','#7a6234'),
       ('Planner','query attributes,\nprice limit,\nsub-queries','#fff','#7a6234'),
       ('Retriever','Eq. (1) s = αs_dense\n+ βs_lex + γs_graph\nEq. (2) weight w_e','#fff','#7a6234'),
       ('Attribute\nanalyst','ranks products,\nforms candidate\nclaims','#fff','#7a6234'),
       ('Verifier','NLI: E⁺ / E⁻\nEq. (3) ρ, v, δ, m\nEq. (4) z','#fff','#7a6234'),
       ('Calibration','Eq. (5) κ = g(z)\n(isotonic)','#fff','#7a6234'),
       ('Synthesizer','Llama 3.2 writes\nfrom verified\nclaims; ungrounded\nsentences dropped','#fff','#7a6234')]
xs=[]
for i,(t,s,fc,ec) in enumerate(names):
    x=x0+i*(w+g); xs.append(x); box(x,y,w,h,t,s if '\n' not in t else '\n'+s,fc,ec)
    if i: arr((x-g,y+h/2),(x,y+h/2))
# KG/index feed retriever
rx=xs[2]+w/2
arr((8.25,4.35),(rx+0.25,y+h),c='#4a5b70'); arr((11.35,4.35),(rx+0.55,y+h),c='#4a5b70')
arr((8.0,4.35),(xs[4]+w/2,y+h),c='#4a5b70',ls='--')
ax.text(xs[4]+w/2+0.08,3.2,'evidence with source,\ntime, version',fontsize=7.5,color='#4a5b70')
# output
ax.add_patch(FancyBboxPatch((3.2,0.35),6.6,0.85,boxstyle="round,pad=0.02,rounding_size=0.12",fc='#e8f3e8',ec='#2e7d32',lw=1.4))
ax.text(6.5,0.95,'Output: top-3 product recommendation',ha='center',fontsize=10.5,weight='bold',va='top')
ax.text(6.5,0.62,'each claim with its label, linked review evidence and calibrated confidence κ',ha='center',fontsize=8.5,va='top')
arr((xs[6]+w/2,y),(9.8,0.8))
fig.savefig('figures/fig1_block_diagram.png')
