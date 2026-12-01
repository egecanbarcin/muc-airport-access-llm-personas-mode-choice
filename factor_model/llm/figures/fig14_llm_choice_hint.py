"""Figure 14: three models x (no hint / FMG hint), single choice, vs FMG.

Run from anywhere: python3 factor_model/llm/figures/fig14_llm_choice_hint.py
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
from matplotlib.patches import Patch
plt.rcParams.update({"font.family":["Inter","DejaVu Sans"],"font.size":10})
D=json.load(open(os.path.join(RES, "llm_choice_hint_base.json")))
A=["rail","parked","dropoff","taxi","rental","bus_other"]; NAMES=["Rail","Parked car","Drop-off","Taxi","Rental","Bus / other"]
W=D["weight"];O=D["obs"]; DARK="#003359"
MOD=[("openai/gpt-6-luna","gpt-6-luna","#0065BD"),("deepseek/deepseek-v4.1-flash-1017","DeepSeek V4.1 Flash","#E37222"),("google/gemma-3-27b-it","Gemma 3 27B","#7F8F00")]
ov={a:sum(O[i][a]*W[i] for i in O)/sum(W.values()) for a in A}
def L(m,h,c): return D["llm"][f"{m}|{h}|{c}"]
def wavg(d,ids): w=np.array([W[i] for i in ids]); return {x:float(np.dot([d[i][x] for i in ids],w)/w.sum()) for x in A}
def mae(d):
    ids=list(d); w=np.array([W[i] for i in ids])
    e=[np.mean([abs(d[i][x]-O[i][x]) for x in A]) for i in ids]; n=[np.mean([abs(ov[x]-O[i][x]) for x in A]) for i in ids]
    return 100*np.dot(e,w)/w.sum(),100*np.dot(n,w)/w.sum()
def clean(a): a.spines[["top","right"]].set_visible(False); a.grid(color="#e8e8e8"); a.set_axisbelow(True)
fig,ax=plt.subplots(2,2,figsize=(13,9.6)); (a1,a2),(a3,a4)=ax
def errpanel(a,c,title):
    x=np.arange(3); wb=0.36; nv=None
    for k,(m,lab,col) in enumerate(MOD):
        e0,nv=mae(L(m,"none",c)); e1,_=mae(L(m,"fmg",c))
        a.bar(k-wb/2,e0,wb-0.03,color=col,alpha=0.38); a.bar(k+wb/2,e1,wb-0.03,color=col)
        a.text(k-wb/2,e0+0.5,f"{e0:.1f}",ha="center",fontsize=9,color="#444"); a.text(k+wb/2,e1+0.5,f"{e1:.1f}",ha="center",fontsize=9.5,weight="bold")
    a.axhline(nv,color="#222",ls="--",lw=1.8); a.text(2.6,nv-1.4,f"naive {nv:.1f}",ha="right",fontsize=9,weight="bold")
    a.set_xticks(x); a.set_xticklabels([m[1] for m in MOD],fontsize=9.5); a.set_ylim(0,30); a.set_ylabel("mean abs. error vs FMG (pp)")
    clean(a); a.grid(axis="x",visible=False)
    a.legend(handles=[Patch(color="#999",alpha=0.38),Patch(color="#555"),Line2D([],[],color="#222",ls="--",lw=1.8)],
             labels=["no hint","with FMG hint (overall shares)","naive benchmark = the hint itself"],frameon=False,fontsize=9,loc="upper left",ncol=1)
    a.set_title(title,loc="left",weight="bold",color=DARK)
errpanel(a1,"A","1 · Persona only (16 personas): the hint does not fix it")
errpanel(a2,"B","2 · Persona + times, costs (6 MVV personas)")
# 3 bias dumbbell, persona only
ids=list(O); o=wavg(O,ids); y=np.arange(6)[::-1]
for k,(m,lab,col) in enumerate(MOD):
    off=(1-k)*0.25
    s0=wavg(L(m,"none","A"),ids); s1=wavg(L(m,"fmg","A"),ids)
    for j,x in enumerate(A):
        v0,v1=100*(s0[x]-o[x]),100*(s1[x]-o[x])
        a3.annotate("",xy=(v1,y[j]+off),xytext=(v0,y[j]+off),arrowprops=dict(arrowstyle="-|>",color=col,lw=1.4,alpha=0.8,shrinkA=4,shrinkB=3))
        a3.scatter([v0],[y[j]+off],s=40,facecolor="white",edgecolor=col,lw=1.4,zorder=3); a3.scatter([v1],[y[j]+off],s=55,color=col,zorder=4)
for yi in y[:-1]: a3.axhline(yi-0.5,color="#eee",lw=0.8)
a3.axvline(0,color="#333",lw=1); a3.set_yticks(y); a3.set_yticklabels(NAMES); a3.set_ylim(-0.6,5.6)
a3.set_xlabel("LLM share minus FMG share (pp), persona only, passenger-weighted"); clean(a3); a3.grid(axis="y",visible=False)
a3.legend(handles=[Line2D([],[],marker="o",ls="",color=c,ms=7) for _,_,c in MOD]+[Line2D([],[],marker="o",ls="",markerfacecolor="white",markeredgecolor="#555",ms=7)],
          labels=[l for _,l,_ in MOD]+["open = no hint, filled = with hint"],frameon=False,fontsize=8.8,loc="lower right")
a3.set_title("3 · Bias: models disagree (rail vs car), hint moves little",loc="left",weight="bold",color=DARK)
# 4 top-mode hits
x=np.arange(3); wb=0.36
for k,(m,lab,col) in enumerate(MOD):
    for j,(h,al) in enumerate((("none",0.38),("fmg",1))):
        d=L(m,h,"A"); hit=sum(max(A,key=lambda q:d[i][q])==max(A,key=lambda q:O[i][q]) for i in d)
        a4.bar(k+(j-0.5)*wb,hit,wb-0.03,color=col,alpha=al); a4.text(k+(j-0.5)*wb,hit+0.2,f"{hit}/16",ha="center",fontsize=9.5,weight="bold" if h=="fmg" else None)
a4.set_xticks(x); a4.set_xticklabels([m[1] for m in MOD],fontsize=9.5); a4.set_ylim(0,16); a4.set_yticks([0,4,8,12,16])
a4.set_ylabel("personas where the LLM's top mode = FMG's top mode"); clean(a4); a4.grid(axis="x",visible=False)
a4.legend(handles=[Patch(color="#999",alpha=0.38),Patch(color="#555")],labels=["no hint","with FMG hint"],frameon=False,fontsize=9,loc="upper right")
a4.set_title("4 · Right top mode for at most half of the personas",loc="left",weight="bold",color=DARK)
fig.suptitle("LLM personas asked for one choice, with and without the FMG hint (today's situation)",x=0.01,ha="left",fontsize=13,weight="bold",color=DARK)
hint_txt = ", ".join(f"{n.split(' /')[0].lower()} {100*ov[a]:.0f}" for a, n in zip(A, NAMES))
fig.text(0.01,0.005,f'Question: "which option does this passenger take?", 10 answers per persona. FMG hint = overall survey shares ({hint_txt} %) = naive benchmark. FMG survey; OpenRouter, Dec 2026.',fontsize=8.2,color="#555")
fig.tight_layout(rect=(0,0.03,1,0.96)); fig.savefig(os.path.join(OUT, "14_llm_choice_hint.png"),dpi=200); fig.savefig(os.path.join(OUT, "14_llm_choice_hint.pdf"))
