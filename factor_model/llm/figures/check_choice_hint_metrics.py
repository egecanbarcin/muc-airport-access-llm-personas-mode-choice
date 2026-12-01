"""Prints error, naive benchmark, top-mode hits, rail rank correlation and bias per model/hint/condition.

Run from anywhere: python3 factor_model/llm/figures/check_choice_hint_metrics.py
"""
import os, json
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RES = os.path.join(ROOT, "factor_model", "results")
from scipy.stats import spearmanr
D=json.load(open(os.path.join(RES, "llm_choice_hint_base.json")))
A=["rail","parked","dropoff","taxi","rental","bus_other"];W=D["weight"];O=D["obs"]
ov={a:sum(O[i][a]*W[i] for i in O)/sum(W.values()) for a in A}
def wavg(d,ids): w=np.array([W[i] for i in ids]); return {x:float(np.dot([d[i][x] for i in ids],w)/w.sum()) for x in A}
def mae(d):
    ids=list(d); w=np.array([W[i] for i in ids])
    e=[np.mean([abs(d[i][x]-O[i][x]) for x in A]) for i in ids]; n=[np.mean([abs(ov[x]-O[i][x]) for x in A]) for i in ids]
    return 100*np.dot(e,w)/w.sum(),100*np.dot(n,w)/w.sum()
for k,d in sorted(D["llm"].items()):
    ids=list(d); e,n=mae(d); s=wavg(d,ids); o=wavg(O,ids)
    hit=sum(max(A,key=lambda x:d[i][x])==max(A,key=lambda x:O[i][x]) for i in ids)
    rho=spearmanr([d[i]["rail"] for i in ids],[O[i]["rail"] for i in ids]).correlation
    print(f"{k.split('/')[1][:14]:15s} MAE {e:5.1f} naive {n:4.1f} ratio {e/n:4.2f} hit {hit}/{len(ids)} rho {rho:5.2f} bias",{x:round(100*(s[x]-o[x])) for x in A})
