"""Share of explained variation per level-of-service term in the Munich MNL
(log-likelihood lost when the term is dropped / LL gain of the full model over
segment-only). Same measure as rows 1-6 of 7_Factors. Derived numbers only."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import estimate_munich_mnl as m
d, have_tt = m.load()
full = m.spec(have_tt)
ll_full = m.fit(d, full)[2]
ll_seg = m.fit(d, m.spec(have_tt, segment_only=True))[2]
gain = ll_full - ll_seg
drops = {"travel_time": lambda t: t[0] != "time",
         "travel_cost": lambda t: t[0] not in ("cost", "cost_business"),
         "urban_structure_controls": lambda t: t[0] not in m.CONTROLS}
out = {"ll_full": round(ll_full, 1), "ll_segment_only": round(ll_seg, 1), "ll_gain_full_vs_segment": round(gain, 1)}
for k, keep in drops.items():
    ll = m.fit(d, [t for t in full if keep(t)])[2]
    out[k] = {"ll_loss": round(ll_full - ll, 1), "share_of_gain": round((ll_full - ll) / gain, 4)}
json.dump(out, open(os.path.join(m.HERE, "results", "munich_mnl_term_importance.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
