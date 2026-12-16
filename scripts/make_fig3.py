import textwrap, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
M='labels/main_labelling.xlsx'
c=pd.read_excel('labels/main_labelling_FINAL.xlsx',sheet_name='Claims'); k=pd.read_excel(M,sheet_name='Key')
d=c.merge(k[['claim_id','group_name','kappa']],on='claim_id'); x=d[d.query_id=='T01']
COL={'S':'#2e7d32','P':'#ef8f00','C':'#c62828','U':'#c62828','X':'#777'}
NAME={'S':'Supported','P':'Partially','C':'Contradicted','U':'Unsupported','X':'Not a claim'}
fig=plt.figure(figsize=(13,8.6),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
ax.text(0.5,0.975,'Query T01: "quiet countertop ice maker for a small apartment"',ha='center',va='top',fontsize=13,weight='bold')
panels=[('Standard RAG','Group 1: Standard RAG',0.02,False),('TrustRAG','Group 2: TrustRAG',0.515,True)]
for grp,title,x0,tr in panels:
    g=x[x.group_name==grp]; w=0.465
    n=len(g); s=(g.final_label=='S').sum(); h=g.final_label.isin(['C','U']).sum()
    ax.add_patch(plt.Rectangle((x0,0.10),w,0.83,fill=False,lw=1.2,ec='#444'))
    ax.text(x0+0.012,0.915,title,fontsize=12,weight='bold',va='top')
    ax.text(x0+0.012,0.885,f"{n} claims: F = {100*s/n:.1f} %,  H = {100*h/n:.1f} %",fontsize=10,va='top',color='#333')
    y=0.85
    for _,r in g.iterrows():
        lab=r.final_label; txt=textwrap.fill(str(r.claim),74 if tr else 74)
        lines=txt.count('\n')+1
        ax.text(x0+0.012,y,NAME[lab],fontsize=8,va='top',color='white',weight='bold',
                bbox=dict(boxstyle='round,pad=0.25',fc=COL[lab],ec='none'))
        extra=f"   κ = {r.kappa:.2f}" if tr else ""
        ax.text(x0+0.105,y,txt+extra if lines==1 else txt,fontsize=8.3,va='top')
        if tr and lines>1: ax.text(x0+0.105,y-0.022*lines,f"κ = {r.kappa:.2f}",fontsize=8.3,va='top')
        y-=0.022*lines+(0.022 if tr and lines>1 else 0)+0.012
    if tr:
        y-=0.01
        ax.text(x0+0.012,y,'Linked evidence (examples)',fontsize=9.5,weight='bold',va='top'); y-=0.03
        for eid,t in [('R002709','"It makes ice quickly and is reasonably quiet."  (CROWNFUL)'),
                      ('R006521','"Very quiet and really nice clean ice."  (EUHOMY 40 lbs)'),
                      ('R001804','"I\'ve been very pleased with this Euhomy ice maker."  (EUHOMY 26 lbs)')]:
            ax.text(x0+0.02,y,f"[{eid}] {t}",fontsize=8.3,va='top',style='italic',color='#333'); y-=0.028
ax.text(0.5,0.06,'Labels are the final reviewer labels. κ = TrustRAG claim confidence (Eq. 4). Standard RAG gives no confidence and no evidence links per claim.',
        ha='center',fontsize=9,color='#444')
fig.savefig('figures/fig3_example_T01.png')
