"""
Policy effects on the rail share from the Munich MNL with GTT (MVV area).

Runs LOCALLY (FMG). Derived results only: results/gtt_mnl_scenarios.json
The cross-district factor model overstates time effects (it also picks up
urban structure), so magnitudes for measures come from this MNL, where the
time coefficient is estimated with costs and urban-structure controls.
Measures and disruptions (GTT weights from data_public/gtt_parameters.json):
  ride -10 min, one change fewer, twice as many trains (schedule delay halved),
  car 10 min slower, S-Bahn 10 / 30 min late (bus unchanged), drop-off kerbside fee.
A delay is treated as known extra time; a real delay also brings the risk of
missing the flight, so these effects are a lower bound.
"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import estimate_factor_model as fm, estimate_munich_mnl as mm
P = json.load(open(os.path.join(HERE, "data_public", "gtt_parameters.json")))["base"]
ALTS = fm.ALTS
g = pd.read_csv(os.path.join(HERE, "data_public", "district_gtt.csv"))
d, _ = mm.load(); d = d.merge(g, on="nuts", how="left").dropna(subset=["gtt_pt"]).reset_index(drop=True)
def set_times(dd, pt, car, bus=None):
    dd = dd.copy(); c = P
    dd["time_rail"] = pt; dd["time_bus_other"] = pt if bus is None else bus
    dd["time_dropoff"] = car; dd["time_taxi"] = car
    dd["time_parked"] = car + c["walk"] * 10; dd["time_rental"] = car + c["walk"] * 15
    return dd
base = set_times(d, d.gtt_pt, d.gtt_car_drive)
terms = mm.spec(True); b = mm.fit(base, terms)[0]
X0, av = mm.design(base, terms); P0 = fm.probs(b, X0, av); w = base[ALTS].values.sum(axis=1)
per_tr = lambda c: np.where(d.transfers > 0, d[c] / np.maximum(d.transfers, 1e-9), 0)
one_less = np.minimum(d.transfers, 1.0) * (P["transfer_penalty_min"] + P["transfer_wait"] * per_tr("transfer_wait") + P["walk"] * per_tr("transfer_walk"))
scen = {"ride 10 min shorter (Express S-Bahn, 2037+)": (d.gtt_pt - 10, d.gtt_car_drive),
        "one change fewer": (d.gtt_pt - one_less, d.gtt_car_drive),
        "twice as many trains (schedule delay halved)": (d.gtt_pt - P["schedule_delay"] * d.sd / 2, d.gtt_car_drive),
        "car 10 min slower (congestion)": (d.gtt_pt, d.gtt_car_drive + 10),
        "S-Bahn 10 min late": (d.gtt_pt + 10, d.gtt_car_drive, d.gtt_pt),
        "S-Bahn 30 min late (major disruption)": (d.gtt_pt + 30, d.gtt_car_drive, d.gtt_pt)}
out = {"model": "Munich MNL, time = GTT", "time_coef_per_gtt_min": round(float(b[[i for i, t in enumerate(terms) if t[0] == "time"][0]]), 4), "effects_rail_pp": {}}
for name, tup in scen.items():
    pt, car = tup[0], tup[1]; bus = tup[2] if len(tup) > 2 else None
    P1 = fm.probs(b, mm.design(set_times(d, pt, car, bus), terms)[0], av)
    tab = {"gtt_change_min_avg": round(float(np.average((pt - d.gtt_pt) - (car - d.gtt_car_drive), weights=w)), 1)}
    for pur, pv in (("private", 0), ("business", 1)):
        for area, m0 in (("Munich city", d.nuts == "DE212"), ("rest of MVV", d.nuts != "DE212")):
            m = ((d.business == pv) & m0).values
            tab[f"{pur} | {area}"] = round(float(100 * np.average(P1[m, 0] - P0[m, 0], weights=w[m])), 2)
    tab["all MVV"] = round(float(100 * np.average(P1[:, 0] - P0[:, 0], weights=w)), 2)
    out["effects_rail_pp"][name] = tab
# cost measure: kerbside fee for drop-off (per car, split over the people in the car)
occ_drop = mm.COSTS["persons_per_vehicle"]["dropoff"]
for name, fee in (("drop-off kerbside fee 5 EUR per car", 5.0), ("drop-off kerbside fee 10 EUR per car", 10.0)):
    d2 = base.copy(); d2["cost_dropoff"] = d2.cost_dropoff + fee / occ_drop
    P1 = fm.probs(b, mm.design(d2, terms)[0], av)
    tab = {"cost_change_eur_per_traveller": round(fee / occ_drop, 2)}
    for j, mode in enumerate(ALTS):
        tab[f"{mode} | all MVV"] = round(float(100 * np.average(P1[:, j] - P0[:, j], weights=w)), 2)
    out["effects_rail_pp"][name] = tab
# parking-price policies (fee per car changes by a percentage; split over the people in the car)
C = mm.COSTS; park_fee = np.where(base.business == 1, C["parking"]["business_eur"], C["parking"]["private_eur"])
occ_car = np.where(base.business == 1, C["persons_per_vehicle"]["business"], C["persons_per_vehicle"]["private"])
res = (base.visitor == 0).values
for name, pct in (("parking fee +20 %", 0.20), ("parking fee -44 % (online pre-booking price)", -0.44)):
    d2 = base.copy(); d2["cost_parked"] = d2.cost_parked + pct * park_fee / occ_car
    P1 = fm.probs(b, mm.design(d2, terms)[0], av)
    tab = {"fee_change_eur_per_car_private_business": [round(pct * C["parking"]["private_eur"], 1), round(pct * C["parking"]["business_eur"], 1)]}
    for j, mode in enumerate(ALTS):
        tab[f"{mode} | residents MVV"] = round(float(100 * np.average(P1[res, j] - P0[res, j], weights=w[res])), 2)
    out["effects_rail_pp"][name] = tab
json.dump(out, open(os.path.join(HERE, "results", "gtt_mnl_scenarios.json"), "w"), indent=2)
print(json.dumps(out, indent=1))
