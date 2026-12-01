"""Figure 13 (shares version): asking for shares vs single choice, today's situation.

Run from anywhere: python3 factor_model/llm/figures/fig13_llm_shares_vs_choice.py
"""
import os, json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager as fm
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))   # repository root
RES = os.path.join(ROOT, "factor_model", "results"); OUT = os.environ.get("FIG_OUT", os.path.join(ROOT, "poster_figures"))
for f in ("/usr/share/fonts/opentype/inter/Inter-Regular.otf", "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
          "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"):
    if os.path.exists(f): fm.fontManager.addfont(f)        # Inter if installed, otherwise DejaVu Sans
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
plt.rcParams.update({"font.family":["Inter","DejaVu Sans"],"font.size":10})
D=json.load(open(os.path.join(RES, "llm_persona_shares_base.json")))
ALTS=["rail","parked","dropoff","taxi","rental","bus_other"]; NAMES=["Rail","Parked car","Drop-off","Taxi","Rental","Bus / other"]
W=D["weight"]; O=D["obs"]; M={"luna":"openai/gpt-6-luna","ds":"deepseek/deepseek-v4.1-flash-1017"}
GREY="#7A7A7A"; DARK="#003359"; LU="#0065BD"; DS="#E37222"; INK="#222"
def S(m,el,c): return D["llm"][f"{M[m]}|{el}|{c}"]
def wavg(d,ids): w=np.array([W[i] for i in ids]); return {x:float(np.dot([d[i][x] for i in ids],w)/w.sum()) for x in ALTS}
overall=wavg(O,list(O))
def mae(d,c):
    ids=list(d); w=np.array([W[i] for i in ids])
    e=[np.mean([abs(d[i][x]-O[i][x]) for x in ALTS]) for i in ids]; n=[np.mean([abs(overall[x]-O[i][x]) for x in ALTS]) for i in ids]
    return 100*np.dot(e,w)/w.sum(), 100*np.dot(n,w)/w.sum()
fig,ax=plt.subplots(2,2,figsize=(13,9.6)); (a1,a2),(a3,a4)=ax
def clean(a): a.spines[["top","right"]].set_visible(False); a.grid(color="#e8e8e8"); a.set_axisbelow(True)
# 1 error: choice vs shares vs naive
labels=["gpt-6-luna\npersona only","gpt-6-luna\n+ times, costs","DeepSeek\npersona only","DeepSeek\n+ times, costs"]
keys=[("luna","A"),("luna","B"),("ds","A"),("ds","B")]
ch=[mae(S(m,"choice",c),c)[0] for m,c in keys]; sh=[mae(S(m,"shares",c),c)[0] for m,c in keys]; nv=[mae(S(m,"shares",c),c)[1] for m,c in keys]
x=np.arange(4); wb=0.34
a1.bar(x-wb/2,ch,wb,color="#C9C9C9",label="asked for one choice")
a1.bar(x+wb/2,sh,wb,color=[LU,LU,DS,DS],label="asked for shares")
for xi,v in zip(x-wb/2,ch): a1.text(xi,v+0.4,f"{v:.1f}",ha="center",fontsize=9,color="#555")
for xi,v in zip(x+wb/2,sh): a1.text(xi,v+0.4,f"{v:.1f}",ha="center",fontsize=9.5,weight="bold")
for xi,v in zip(x,nv): a1.plot([xi-0.42,xi+0.42],[v,v],color="#222",lw=2,ls="--")
a1.set_xticks(x); a1.set_xticklabels(labels,fontsize=9); a1.set_ylabel("mean abs. error vs FMG (pp)"); a1.set_ylim(0,30); clean(a1); a1.grid(axis="x",visible=False)
a1.legend(handles=[plt.Rectangle((0,0),1,1,color="#C9C9C9"),plt.Rectangle((0,0),1,1,color=LU),Line2D([],[],color="#222",ls="--",lw=2)],labels=["asked for one choice","asked for shares","naive benchmark (average shares)"],frameon=False,fontsize=9,loc="upper right")
a1.set_title("1 · Asked for shares, both LLMs beat the naive benchmark",loc="left",weight="bold",color=DARK)
# 2 scatter rail per persona, shares (A), choice faint
ids=list(O)
for m,col,lab in (("luna",LU,"gpt-6-luna"),("ds",DS,"DeepSeek")):
    c=S(m,"choice","A"); s=S(m,"shares","A")
    a2.scatter([100*O[i]["rail"] for i in ids],[100*c[i]["rail"] for i in ids],s=[25+700*W[i] for i in ids],facecolor="none",edgecolor=col,alpha=0.35,lw=1)
    a2.scatter([100*O[i]["rail"] for i in ids],[100*s[i]["rail"] for i in ids],s=[25+700*W[i] for i in ids],color=col,alpha=0.85,edgecolor="white",lw=1,label=f"{lab}, shares (ρ = {spearmanr([s[i]['rail'] for i in ids],[O[i]['rail'] for i in ids]).correlation:.2f})")
a2.plot([0,100],[0,100],color=GREY,ls="--",lw=1.2); a2.text(78,82,"LLM = FMG",color=GREY,fontsize=9,rotation=37)
a2.set_xlim(0,100); a2.set_ylim(-3,103); a2.set_xlabel("FMG rail share per persona (%)"); a2.set_ylabel("LLM rail share per persona (%)"); clean(a2)
h,l=a2.get_legend_handles_labels(); h.append(Line2D([],[],marker="o",ls="",markerfacecolor="none",markeredgecolor=GREY,ms=8)); l.append("open circles: asked for one choice")
a2.legend(h,l,frameon=False,fontsize=8.8,loc="lower right")
a2.set_title("2 · Rail per persona: shares follow the diagonal, choices jump to 0/100 %",loc="left",weight="bold",color=DARK,fontsize=10.5)
# 3 bias per mode, persona only
y=np.arange(6)[::-1]; o=wavg(O,ids)
for k,(m,el,col,mk,off,alpha) in enumerate((("luna","choice",LU,"o",0.27,0.35),("luna","shares",LU,"o",0.09,1),("ds","choice",DS,"o",-0.09,0.35),("ds","shares",DS,"o",-0.27,1))):
    s=wavg(S(m,el,"A"),ids); v=[100*(s[x]-o[x]) for x in ALTS]
    a3.scatter(v,y+off,s=70,color=col,alpha=alpha,edgecolor="white",zorder=3)
for yi in y: a3.axhline(yi-0.45,color="#f0f0f0",lw=0.8)
a3.axvline(0,color="#333",lw=1); a3.set_yticks(y); a3.set_yticklabels(NAMES); a3.set_xlabel("LLM share minus FMG share (pp), persona only, passenger-weighted"); clean(a3); a3.grid(axis="y",visible=False)
a3.legend(handles=[Line2D([],[],marker="o",ls="",color=LU,alpha=0.35,ms=8),Line2D([],[],marker="o",ls="",color=LU,ms=8),Line2D([],[],marker="o",ls="",color=DS,alpha=0.35,ms=8),Line2D([],[],marker="o",ls="",color=DS,ms=8)],
           labels=["gpt-6-luna, choice","gpt-6-luna, shares","DeepSeek, choice","DeepSeek, shares"],frameon=False,fontsize=8.8,loc="lower right")
a3.set_title("3 · Bias shrinks: rail still a bit high, drop-off a bit low",loc="left",weight="bold",color=DARK)
# 4 all passengers mode split, condition B (6 MVV personas), shares
idsB=list(S("luna","shares","B")); oB=wavg(O,idsB); lB=wavg(S("luna","shares","B"),idsB); dB=wavg(S("ds","shares","B"),idsB)
x=np.arange(6); wb=0.26
for off,d,col,lab in ((-wb,oB,"#222","FMG survey"),(0,lB,LU,"gpt-6-luna, shares"),(wb,dB,DS,"DeepSeek, shares")):
    vals=[100*d[k] for k in ALTS]; a4.bar(x+off,vals,wb-0.03,color=col,label=lab)
    for xi,v in zip(x+off,vals): a4.text(xi,v+0.8,f"{v:.0f}",ha="center",fontsize=8.5)
a4.set_xticks(x); a4.set_xticklabels(NAMES,fontsize=9); a4.set_ylabel("share of passengers (%)"); a4.set_ylim(0,60); clean(a4); a4.grid(axis="x",visible=False); a4.legend(frameon=False,fontsize=9,loc="upper right")
a4.set_title("4 · Munich area, all passengers: close to the survey",loc="left",weight="bold",color=DARK)
fig.suptitle("How you ask decides: LLM personas asked for shares instead of single choices (today's situation)",x=0.01,ha="left",fontsize=13,weight="bold",color=DARK)
fig.text(0.01,0.005,"Shares: \"of 100 such passengers, how many use each option\", 5 answers per prompt (DeepSeek: 17 of 110 empty). Choices: one passenger, 10 answers per prompt. Persona only = 16 personas; + times, costs = 6 MVV personas (panel 4). FMG 2024; OpenRouter, 30 Nov 2026.",fontsize=8.3,color="#555")
fig.tight_layout(rect=(0,0.03,1,0.96)); fig.savefig(os.path.join(OUT, "13_llm_shares_vs_choice.png"),dpi=200); fig.savefig(os.path.join(OUT, "13_llm_shares_vs_choice.pdf"))
print([round(v,1) for v in ch],[round(v,1) for v in sh],[round(v,1) for v in nv])
