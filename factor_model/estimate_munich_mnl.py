"""
Munich MNL: access mode choice for the MVV area (Munich city and the 17
districts in the MVV fare network 2026), with travel cost and, once r5r has
run, travel time as generic level-of-service variables.

Runs LOCALLY. FMG data stay on this machine; only derived results are written
to factor_model/results/munich_mnl.json and .md.

Utility of alternative j for a district x purpose x resident/visitor cell:
    V_j = ASC_j + shift_j(business) + shift_j(visitor)
          + b_cost * cost_j + b_cost_bus * cost_j * business
          [+ b_time * time_j]                     (when r5r travel times exist)
          + c_j1 * ln(settlement density) + c_j2 * everyday PT share (MiD)   (urban-structure controls)
Rail is the reference. Parking is unavailable to visitors. Costs are per
traveller in EUR from public 2026 tariffs (data_public/munich_costs_2026.json);
MVV fare zones per district are estimates to verify (data_public/mvv_district_zones.csv).

Usage: python3 factor_model/estimate_munich_mnl.py
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimate_factor_model as fm

HERE = fm.HERE
COSTS = json.load(open(os.path.join(HERE, "data_public", "munich_costs_2026.json"), encoding="utf-8"))
ZONES = pd.read_csv(os.path.join(HERE, "data_public", "mvv_district_zones.csv"))
ALTS = fm.ALTS                     # rail, parked, dropoff, taxi, rental, bus_other

def rail_fare(zone, via_m):
    fares = COSTS["mvv_single_fare_by_zones_eur"]
    z = 0 if str(zone) == "M" else int(zone)
    n = 2 + max(z, 5) if via_m == "yes" else abs(z - 5) + 1
    return fares[str(min(n, 14))]

def taxi_fare(road_km, city):
    t = COSTS["taxi"]
    if city: return t["fixed_city_airport_eur"]
    return t["base_eur"] + t["per_km_first_7_eur"] * min(road_km, 7) + t["per_km_after_7_eur"] * max(road_km - 7, 0)

def load():
    region = "^(" + "|".join(ZONES.nuts) + ")$"
    d, _ = fm.load(region)                          # FMG cells (local) + public zone table
    z = pd.read_csv(fm.PUBLIC_FILE).set_index("nuts")
    have_tt = os.path.exists(fm.TT_FILE)
    tt = pd.read_csv(fm.TT_FILE).set_index("nuts") if have_tt else None
    zn = ZONES.set_index("nuts")
    fuel = COSTS["fuel"]["eur_per_litre"] * COSTS["fuel"]["litres_per_100km"] / 100
    occ = COSTS["persons_per_vehicle"]; park = COSTS["parking"]
    rows = []
    for _, r in d.iterrows():
        km = z.loc[r.nuts, "dist_pw_km"] * COSTS["road_km_factor"]["value"]
        city = r.nuts == "DE212"
        occ_car = occ["business"] if r.business else occ["private"]
        fare = rail_fare(zn.loc[r.nuts, "mvv_zone_estimate"], zn.loc[r.nuts, "route_via_zone_M"])
        c = {"rail": fare,
             "parked": (fuel * km + (park["business_eur"] if r.business else park["private_eur"])) / occ_car,
             "dropoff": (2 * fuel * km + COSTS["dropoff_kerb_fee_eur"]["value"]) / occ["dropoff"],
             "taxi": taxi_fare(km, city) / occ_car,
             "rental": 0.0,                         # no comparable public price: absorbed by its constant
             "bus_other": COSTS["lufthansa_express_bus_eur"]["value"] if city else fare}
        row = {f"cost_{a}": c[a] for a in ALTS}
        if have_tt:
            t_pt, t_car = tt.loc[r.nuts, "tt_pt"], tt.loc[r.nuts, "tt_car"]
            row.update({"time_rail": t_pt, "time_parked": t_car + 10, "time_dropoff": t_car, "time_taxi": t_car,
                        "time_rental": t_car + 15, "time_bus_other": t_pt})
        rows.append(row)
    d = pd.concat([d.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    if have_tt: d = d.dropna(subset=[f"time_{a}" for a in ALTS])
    return d.reset_index(drop=True), have_tt

CONTROLS = ["ln_dens", "pt_habit"]   # urban structure: without them, travel time also absorbs "city vs countryside"

def spec(have_tt, segment_only=False, controls=True):
    terms = []
    for a in ALTS[1:]:
        terms += [("asc", a), ("business", a)] + ([("visitor", a)] if a != "parked" else [])
    if not segment_only:
        terms += [("cost", None), ("cost_business", None)] + ([("time", None)] if have_tt else [])
        if controls:
            terms += [(v, a) for v in CONTROLS for a in ALTS[1:]]
    return terms

def design(d, terms):
    X = np.zeros((len(d), len(ALTS), len(terms)))
    for k, (v, a) in enumerate(terms):
        if a is not None:
            j = ALTS.index(a)
            X[:, j, k] = 1.0 if v == "asc" else d[v].values
        else:
            for j, alt in enumerate(ALTS):
                if v == "cost": X[:, j, k] = d[f"cost_{alt}"].values
                if v == "cost_business": X[:, j, k] = d[f"cost_{alt}"].values * d.business.values
                if v == "time": X[:, j, k] = d[f"time_{alt}"].values
    avail = np.ones((len(d), len(ALTS))); avail[:, ALTS.index("parked")] = 1 - d.visitor.values
    return X, avail

def fit(d, terms):
    X, avail = design(d, terms); N = d[ALTS].values
    b, se, ll = fm.mle(X, avail, N)
    return b, se, ll, X, avail

def main():
    d, have_tt = load()
    terms = spec(have_tt); b, se, ll, X, avail = fit(d, terms)
    ll_seg = fit(d, spec(have_tt, segment_only=True))[2]
    coef = {(f"{v}" if a is None else f"{v}:{a}"): (float(x), float(s)) for (v, a), x, s in zip(terms, b, se)}
    N = d[ALTS].values; P = fm.probs(b, X, avail); w = N.sum(axis=1)
    res = {"area": "MVV 2026 (Munich city + 17 districts)", "cells": int(len(d)), "districts": int(d.nuts.nunique()),
           "travel_times_used": have_tt, "loglik": round(ll, 1), "loglik_segment_only": round(ll_seg, 1),
           "lr_test_los_vs_segment_only": round(2 * (ll - ll_seg), 1),
           "coefficients": {k: {"beta": round(v[0], 4), "se": round(v[1], 4), "t": round(v[0] / v[1], 1) if v[1] > 0 else None}
                            for k, v in coef.items()}}
    bc, bcb = coef["cost"][0], coef["cost_business"][0]
    if have_tt:   # value of travel time savings, EUR per hour
        bt = coef["time"][0]
        res["value_of_time_eur_per_h"] = {"private": round(60 * bt / bc, 1) if bc < 0 else None,
                                          "business": round(60 * bt / (bc + bcb), 1) if bc + bcb < 0 else None}
    # what-if effects on shares (pp), weighted by passengers
    def shift(col_prefix, alt, delta):
        d2 = d.copy(); d2[f"{col_prefix}_{alt}"] = d2[f"{col_prefix}_{alt}"] + delta
        P2 = fm.probs(b, design(d2, terms)[0], avail)
        return {a: round(float(100 * np.average(P2[:, j] - P[:, j], weights=w)), 2) for j, a in enumerate(ALTS)}
    eff = {"parking +10 EUR per traveller": shift("cost", "parked", 10.0),
           "taxi +10 EUR per traveller": shift("cost", "taxi", 10.0),
           "rail fare +2 EUR": shift("cost", "rail", 2.0)}
    if have_tt:
        eff["rail 10 min faster"] = shift("time", "rail", -10.0)
        eff["car modes 10 min slower (congestion)"] = None
        d2 = d.copy()
        for a in ["parked", "dropoff", "taxi", "rental"]: d2[f"time_{a}"] += 10
        P2 = fm.probs(b, design(d2, terms)[0], avail)
        eff["car modes 10 min slower (congestion)"] = {a: round(float(100 * np.average(P2[:, j] - P[:, j], weights=w)), 2)
                                                       for j, a in enumerate(ALTS)}
    res["effects_pp"] = eff
    # robustness: same model without controls, and without Munich city
    def vot_row(data, ctrl):
        t = spec(have_tt, controls=ctrl); bb, ss, l, *_ = fit(data, t); k = {x: i for i, x in enumerate(t)}
        row = {"loglik": round(l, 1), "cost": round(float(bb[k[("cost", None)]]), 4),
               "t_cost": round(float(bb[k[("cost", None)]] / ss[k[("cost", None)]]), 1)}
        if have_tt:
            bt, bc, bcb = bb[k[("time", None)]], bb[k[("cost", None)]], bb[k[("cost_business", None)]]
            row.update({"time": round(float(bt), 4), "t_time": round(float(bt / ss[k[("time", None)]]), 1),
                        "vot_private": round(float(60 * bt / bc), 1) if bc < 0 else None,
                        "vot_business": round(float(60 * bt / (bc + bcb)), 1) if bc + bcb < 0 else None})
        return row
    nomuc = d[d.nuts != "DE212"].reset_index(drop=True)
    res["robustness"] = {"main: with urban-structure controls": vot_row(d, True),
                         "without controls": vot_row(d, False),
                         "with controls, without Munich city": vot_row(nomuc, True)}
    # leave-one-district-out prediction error vs segment-only model
    obs = N / w[:, None]; e_m = []; e_s = []
    for nuts in d.nuts.unique():
        te = (d.nuts == nuts).values
        bm = fit(d[~te], terms)[0]; bs = fit(d[~te], spec(have_tt, True))[0]
        Xt, at = design(d[te], terms); Xs, _ = design(d[te], spec(have_tt, True))
        e_m.append(np.abs(fm.probs(bm, Xt, at) - obs[te]).mean(axis=1) @ w[te])
        e_s.append(np.abs(fm.probs(bs, Xs, at) - obs[te]).mean(axis=1) @ w[te])
    res["leave_one_district_out_mae_pp"] = {"with_cost_time": round(100 * sum(e_m) / w.sum(), 2),
                                            "segment_only": round(100 * sum(e_s) / w.sum(), 2)}
    out = os.path.join(HERE, "results"); os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "munich_mnl.json"), "w"), indent=1, ensure_ascii=False)
    L = [f"# Munich MNL ({res['area']}), derived results only\n",
         f"{res['cells']} cells in {res['districts']} districts. Travel times used: {have_tt}.",
         f"Log-likelihood {res['loglik']} vs {res['loglik_segment_only']} with segment only "
         f"(LR = {res['lr_test_los_vs_segment_only']}).\n", "## Level-of-service coefficients\n",
         "| term | beta | se | t |", "|---|---|---|---|"]
    L += [f"| {k} | {v['beta']} | {v['se']} | {v['t']} |" for k, v in res["coefficients"].items()
          if k.split(":")[0] in ("cost", "cost_business", "time")]
    if have_tt: L += [f"\nValue of time (EUR/h): {res['value_of_time_eur_per_h']}"]
    L += ["\n## Robustness\n", "| version | LL | cost (t) | time (t) | VOT private | VOT business |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['loglik']} | {v['cost']} ({v['t_cost']}) | {v.get('time')} ({v.get('t_time')}) | "
          f"{v.get('vot_private')} | {v.get('vot_business')} |" for k, v in res["robustness"].items()]
    L += ["\n## What-if effects on mode shares (percentage points)\n", "| change | " + " | ".join(ALTS) + " |",
          "|---" * (len(ALTS) + 1) + "|"]
    L += [f"| {k} | " + " | ".join(str(round(v[a], 1)) for a in ALTS) + " |" for k, v in eff.items()]
    L += [f"\n## Leave-one-district-out error: {res['leave_one_district_out_mae_pp']['with_cost_time']} pp with cost/time "
          f"vs {res['leave_one_district_out_mae_pp']['segment_only']} pp segment only.\n"]
    open(os.path.join(out, "munich_mnl.md"), "w").write("\n".join(L)); print("\n".join(L))

if __name__ == "__main__":
    main()
