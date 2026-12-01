"""
Munich MNL: what-if effects and leave-one-district-out error WITH vs WITHOUT
the urban-structure controls (ln settlement density, everyday PT share from MiD),
plus the public 2026 access-cost and travel-time table per MVV district.

Runs LOCALLY (reads FMG cells through estimate_munich_mnl.load()).
Writes derived results only:
  factor_model/results/munich_mnl_controls_comparison.json
  factor_model/data_public/munich_access_costs_by_district.csv   (public inputs only, no FMG counts)

Usage: python3 factor_model/scripts/munich_mnl_controls_comparison.py
"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import estimate_factor_model as fm
import estimate_munich_mnl as mm

ALTS = mm.ALTS


def scenario_effects(d, terms, b, avail):
    X, _ = mm.design(d, terms)
    P = fm.probs(b, X, avail)
    w = d[ALTS].values.sum(axis=1)

    def diff(d2):
        P2 = fm.probs(b, mm.design(d2, terms)[0], avail)
        return {a: round(float(100 * np.average(P2[:, j] - P[:, j], weights=w)), 2) for j, a in enumerate(ALTS)}

    out = {}
    for name, col, delta in [("parking +10 EUR per traveller", "cost_parked", 10.0),
                             ("taxi +10 EUR per traveller", "cost_taxi", 10.0),
                             ("rail fare +2 EUR", "cost_rail", 2.0),
                             ("rail 10 min faster", "time_rail", -10.0)]:
        d2 = d.copy(); d2[col] = d2[col] + delta; out[name] = diff(d2)
    d2 = d.copy()
    for a in ["parked", "dropoff", "taxi", "rental"]:
        d2[f"time_{a}"] = d2[f"time_{a}"] + 10
    out["car modes 10 min slower (congestion)"] = diff(d2)
    return out


def lodo_mae(d, terms):
    N = d[ALTS].values; w = N.sum(axis=1); obs = N / w[:, None]; e = []
    for nuts in d.nuts.unique():
        te = (d.nuts == nuts).values
        b = mm.fit(d[~te], terms)[0]
        Xt, at = mm.design(d[te], terms)
        e.append(np.abs(fm.probs(b, Xt, at) - obs[te]).mean(axis=1) @ w[te])
    return round(100 * sum(e) / w.sum(), 2)


def main():
    d, have_tt = mm.load()
    if not have_tt:
        sys.exit("district_travel_times.csv missing: run r5r_district_travel_times.R first")
    res = {"_about": "Derived results only. Same data and model as estimate_munich_mnl.py; "
                     "'with controls' = main specification, 'without controls' drops ln_dens and pt_habit.",
           "travel_time_file_mtime": pd.Timestamp(os.path.getmtime(fm.TT_FILE), unit="s").strftime("%Y-%m-%d %H:%M")}
    for label, ctrl in [("with_controls", True), ("without_controls", False)]:
        terms = mm.spec(True, controls=ctrl)
        b, se, ll, X, avail = mm.fit(d, terms)
        k = {t: i for i, t in enumerate(terms)}
        bc, bcb, bt = (b[k[("cost", None)]], b[k[("cost_business", None)]], b[k[("time", None)]])
        res[label] = {
            "loglik": round(float(ll), 1),
            "n_parameters": len(terms),
            "level_of_service": {v: {"beta": round(float(b[k[(v, None)]]), 4), "se": round(float(se[k[(v, None)]]), 4),
                                     "t": round(float(b[k[(v, None)]] / se[k[(v, None)]]), 1)}
                                 for v in ["cost", "cost_business", "time"]},
            "value_of_time_eur_per_h": {"private": round(float(60 * bt / bc), 1),
                                        "business": round(float(60 * bt / (bc + bcb)), 1)},
            "effects_pp": scenario_effects(d, terms, b, avail),
            "leave_one_district_out_mae_pp": lodo_mae(d, terms),
        }
    res["segment_only_leave_one_district_out_mae_pp"] = lodo_mae(d, mm.spec(True, segment_only=True))
    out = os.path.join(HERE, "results", "munich_mnl_controls_comparison.json")
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)

    # public cost/time table: one row per district x purpose (costs depend on purpose, not on FMG counts)
    cols = ["nuts", "business"] + [f"cost_{a}" for a in ALTS] + [f"time_{a}" for a in ALTS]
    t = d[cols].drop_duplicates(["nuts", "business"]).copy()
    names = mm.ZONES.set_index("nuts")["district"]
    t.insert(1, "district", t.nuts.map(names))
    t["purpose"] = np.where(t.business == 1, "business", "private"); t = t.drop(columns="business")
    t = t.sort_values(["purpose", "nuts"]).round(2)
    t.to_csv(os.path.join(HERE, "data_public", "munich_access_costs_by_district.csv"), index=False)
    print(json.dumps({k: v for k, v in res.items() if k != "_about"}, indent=1)[:3000])
    print("rows in cost table:", len(t))


if __name__ == "__main__":
    main()
