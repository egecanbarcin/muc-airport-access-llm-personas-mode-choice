"""
Generalised Travel Time (GTT): how much do PT and car travel times matter for
the access mode to MUC, by location and trip purpose?

Part 1 (public data only, r5r output):
  Reads factor_model/data_public/r5r_steps/gtt_chunks/<window>_###.csv (from
  r5r_gtt_components.R; windows early 04:00, morning 08:00, afternoon 12:00) and
  builds, per district and window, then combined with the window weights from
  data_derived_fmg/gtt_window_weights.json (departing passengers per flight hour,
  FMG flight plans, derived shares only):
    - the parts of the PT trip (walk, ride, waiting at transfers, transfers),
    - the arrival headway at MUC and the schedule delay SD,
    - GTT for PT and for the car modes, the waiting time equivalent (WTE),
  using the weights in data_public/gtt_parameters.json.
  Output: factor_model/data_public/district_gtt.csv (public).

Part 2 (runs LOCALLY, FMG data; writes derived results only):
  A. Bavaria factor model (district cells): raw door-to-door time vs GTT, as a
     ratio and as a difference PT - car; does the GTT effect differ by purpose,
     traveller type or location band; a component model that estimates the
     weights from the data. Judged by log-likelihood, BIC and 5-fold held-out
     error. No p-values.
  B. Effects on the rail share (pp) of four measures, by purpose x location band.
  C. Munich MNL (MVV area, with costs): raw time vs GTT, value of time on a GTT
     basis, generalised cost GC per mode.
  Output: factor_model/results/gtt_model.json and gtt_model.md

Usage: python3 factor_model/scripts/gtt_model.py            (both parts)
       python3 factor_model/scripts/gtt_model.py --part1     (public part only)
"""
import glob, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # factor_model/
sys.path.insert(0, HERE)
STEP_DIR = os.environ.get("GTT_STEP_DIR", os.path.join(HERE, "data_public", "r5r_steps"))
OUT_DIR = os.environ.get("GTT_OUT_DIR", HERE)                           # for test runs
PARAMS = json.load(open(os.path.join(HERE, "data_public", "gtt_parameters.json"), encoding="utf-8"))
DIST_GTT = os.path.join(OUT_DIR, "data_public", "district_gtt.csv")
WINDOW = 60          # departure window of r5r_gtt_components.R (minutes)
DEFF = 1.5           # design effect, as in test_factor_combinations.py
MAX_NO_PT = 0.25     # districts with more than 25 % of cells without PT to MUC within 4 h are left out
BANDS = ["Munich city", "Rest of MVV", "Bavaria < 100 km", "Bavaria >= 100 km"]


# ============================================================== Part 1: public
def gtt_pt(c, w):
    return (w["walk"] * (c.access + c.egress + c.transfer_walk) + c.ride + w["transfer_wait"] * c.transfer_wait
            + w["transfer_penalty_min"] * c.transfers + w["schedule_delay"] * c.sd)


def cell_components(raw):
    """One row per origin cell from the 60 one-minute departures."""
    raw = raw[raw.total_time.notna()].copy()     # minutes without any trip within max_trip_duration
    t = raw.departure_time.astype(str).str.split(":", expand=True).astype(int)
    raw = raw.assign(dep=t[0] * 60 + t[1])
    raw["arr"] = raw.dep + raw.total_time
    out = []
    for cid, g in raw.groupby("from_id"):
        # a "connection" = one arrival time at MUC; the planned trip is the LATEST departure that still
        # makes it (leave home just in time), so the wait at the first stop is about zero
        # arrivals within 1 minute of each other are the same train (rounding of r5r's minute values)
        g = g.sort_values("arr")
        g = g.assign(conn=(g.arr.diff().fillna(99) > 1).cumsum())
        plan = g.sort_values("dep").groupby("conn").tail(1).sort_values("arr")
        arr = plan.arr.values
        # the last connection is cut off by the end of the window (its latest departure is just the last
        # minute, so it carries a first-stop wait): it counts for the headway, not for the trip parts
        if len(plan) > 1 and plan.dep.iloc[-1] == g.dep.max():
            plan = plan.iloc[:-1]
        if len(arr) >= 2:
            h = np.diff(arr).astype(float)
            sd = float((h ** 2).sum() / (2 * h.sum()))
        else:
            sd = WINDOW / 2.0            # one connection per hour or less: lower bound
        out.append({"id": cid, "connections_per_h": 60.0 / (2 * sd), "sd": sd,
                    "access": plan.access_time.mean(), "egress": plan.egress_time.mean(),
                    "transfer_walk": plan.transfer_time.mean(), "ride": plan.ride_time.mean(),
                    "transfer_wait": plan.wait_time.mean(), "transfers": np.maximum(plan.n_rides - 1, 0).mean(),
                    "n_rides": plan.n_rides.mean(), "raw_median": float(g.total_time.median()),
                    "wait_single_ride": plan.loc[plan.n_rides == 1, "wait_time"].mean(),
                    "parts_gap": float((plan.access_time + plan.wait_time + plan.ride_time + plan.transfer_time
                                        + plan.egress_time - plan.total_time).abs().mean())})
    return pd.DataFrame(out)


WINDOWS = ("early", "morning", "afternoon")
WEIGHTS_FILE = os.path.join(HERE, "data_derived_fmg", "gtt_window_weights.json")
DIST_COLS = ["raw_median", "access", "egress", "transfer_walk", "ride", "transfer_wait", "transfers", "n_rides",
             "connections_per_h", "sd", "wte", "gtt_pt", "gtt_pt_low", "gtt_pt_high"]


def window_weights():
    if os.path.exists(WEIGHTS_FILE):
        return json.load(open(WEIGHTS_FILE))["weights"]
    print("WARNING: data_derived_fmg/gtt_window_weights.json missing (run scripts/airside_window_weights.py); equal weights used")
    return {w: 1 / 3 for w in WINDOWS}


def district_means(cells):
    rows = []
    for nuts, g in cells.groupby("nuts"):
        r = {"nuts": nuts, "n_cells": len(g), "share_cells_no_pt": float(np.average(g.ride.isna(), weights=g.w))}
        gg = g[g.ride.notna()]
        for c in DIST_COLS:
            r[c] = float(np.average(gg[c], weights=gg.w)) if len(gg) else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("nuts")


def part1():
    files = sorted(glob.glob(os.path.join(STEP_DIR, "gtt_chunks", "*_[0-9][0-9][0-9].csv")))
    if not files: sys.exit("No r5r GTT chunks found. Run factor_model/r5r_gtt_components.R in RStudio first.")
    orig = pd.read_csv(os.path.join(STEP_DIR, "gtt_origins.csv"))
    wts = window_weights()
    per_win, diag = {}, {"windows": {}}
    for win in WINDOWS:
        fw = [f for f in files if os.path.basename(f).startswith(win + "_")]
        if not fw: continue
        raw = pd.concat([x for x in (pd.read_csv(f) for f in fw) if len(x)], ignore_index=True)
        cells = orig.merge(cell_components(raw), on="id", how="left")
        for k in ("base", "low", "high"):
            cells["gtt_pt" + ("" if k == "base" else "_" + k)] = gtt_pt(cells, PARAMS[k])
        cells["wte"] = PARAMS["base"]["transfer_wait"] * cells.transfer_wait + PARAMS["base"]["schedule_delay"] * cells.sd
        per_win[win] = district_means(cells)
        diag["windows"][win] = {"chunk_files": len(fw), "cells_with_pt": int(cells.ride.notna().sum()), "cells": int(len(cells)),
                                "mean_abs_gap_parts_vs_total_min": round(float(cells.parts_gap.mean()), 2),
                                "mean_wait_on_single_ride_trips_min": round(float(cells.wait_single_ride.mean()), 2)}
    missing = [w for w in WINDOWS if w not in per_win]
    if missing: print("WARNING: windows without chunks:", missing, "- the weights are re-scaled over the others")
    # combine the windows, weighted by departing passengers per flight hour (FMG flight plans)
    nuts = sorted(set().union(*[set(d.index) for d in per_win.values()]))
    dist = pd.DataFrame(index=pd.Index(nuts, name="nuts"))
    for c in ["share_cells_no_pt"] + DIST_COLS:
        num = pd.Series(0.0, index=dist.index); den = pd.Series(0.0, index=dist.index)
        for win, dw in per_win.items():
            v = dw[c].reindex(dist.index); ok = v.notna()
            num[ok] += wts[win] * v[ok]; den[ok] += wts[win]
        dist[c] = num / den.replace(0, np.nan)
    for win, dw in per_win.items():          # time of day, kept for reporting
        for c in ("gtt_pt", "sd", "raw_median", "share_cells_no_pt", "connections_per_h"):
            dist[f"{c}_{win}"] = dw[c].reindex(dist.index)
    dist["n_cells"] = per_win[next(iter(per_win))]["n_cells"].reindex(dist.index)
    dist = dist.reset_index()
    tt = pd.read_csv(os.path.join(HERE, "data_public", "district_travel_times.csv"))[["nuts", "tt_car"]]
    dist = dist.merge(tt, on="nuts", how="left")
    car, ww = PARAMS["car"], PARAMS["base"]
    dist["gtt_car_drive"] = car["congestion_factor"] * dist.tt_car + car["dropoff_extra_min"]
    dist["gtt_parked"] = car["congestion_factor"] * dist.tt_car + ww["walk"] * car["parked_access_walk_min"]
    dist["gtt_rental"] = car["congestion_factor"] * dist.tt_car + ww["walk"] * car["rental_access_walk_min"]
    dist["gtt_taxi"] = car["congestion_factor"] * dist.tt_car + ww["transfer_wait"] * car["taxi_wait_min"]
    dist["gtt_ratio"] = dist.gtt_pt / dist.gtt_car_drive
    dist["gtt_diff"] = dist.gtt_pt - dist.gtt_car_drive
    dist["raw_ratio"] = dist.raw_median / dist.tt_car
    os.makedirs(os.path.dirname(DIST_GTT), exist_ok=True)
    dist.round(3).to_csv(DIST_GTT, index=False)
    diag.update({"districts": int(len(dist)), "window_weights": wts,
                 "_reading": "parts_gap ~0: the five parts add up to total_time. wait on single-ride trips ~0: "
                             "wait_time is first-stop waiting, which the latest-departure rule removes, so on "
                             "multi-ride trips it is waiting at transfers."})
    print(f"Part 1: {len(dist)} districts -> {DIST_GTT}\n  diagnostics: {diag}")
    return dist, diag


# ============================================================== Part 2: FMG (local)
def design(d, terms):
    """terms: (alt, var) as in the factor model, plus ('nonrail', var) = one coefficient shared by all
    non-rail modes, i.e. minus the effect of var on rail (rail is the reference)."""
    ALTS = fm.ALTS
    X = np.zeros((len(d), len(ALTS), len(terms)))
    for k, (a, v) in enumerate(terms):
        if a == "nonrail": X[:, 1:, k] = d[v].values[:, None]
        else: X[:, ALTS.index(a), k] = 1.0 if v == "const" else d[v].values
    avail = np.ones((len(d), len(ALTS))); avail[:, ALTS.index("parked")] = 1 - d.visitor.values
    return X, avail


def fit(d, terms):
    X, avail = design(d, terms)
    b, se, ll = fm.mle(X, avail, d[fm.ALTS].values)
    return b, se, ll


def add_vars(d):
    d = d.copy()
    d["r_raw"] = d.raw_median / d.tt_car
    d["r_gtt"] = d.gtt_pt / d.gtt_car_drive
    d["x_raw"] = (d.raw_median - d.tt_car) / 10
    for s in ("", "_low", "_high"):
        d["x_gtt" + s] = (d["gtt_pt" + s] - d.gtt_car_drive) / 10
    d["x_gtt_bus"] = d.x_gtt * d.business
    d["x_gtt_vis"] = d.x_gtt * d.visitor
    for i, b in enumerate(BANDS[1:], 1):
        d[f"x_gtt_band{i}"] = d.x_gtt * (d.band == b)
    d["c_ride"] = d.ride / 10; d["c_walk"] = (d.access + d.egress + d.transfer_walk) / 10
    d["c_wait"] = d.transfer_wait / 10; d["c_sd"] = d.sd / 10; d["c_tr"] = d.transfers
    d["c_car"] = d.gtt_car_drive / 10
    return d


def bands(nuts, dist_km):
    import estimate_munich_mnl as mm
    mvv = set(mm.ZONES.nuts)
    return np.where(nuts == "DE212", BANDS[0], np.where(nuts.isin(mvv), BANDS[1],
                    np.where(dist_km < 100, BANDS[2], BANDS[3])))


def part2(dist):
    global fm
    import estimate_factor_model as fm
    ALTS = fm.ALTS
    d, _ = fm.load("DE2")                       # FMG district cells (local) + public zone variables
    d[ALTS] = d[ALTS] / DEFF
    z = pd.read_csv(fm.PUBLIC_FILE)[["nuts", "dist_pw_km"]]
    keep = dist[dist.share_cells_no_pt <= MAX_NO_PT]
    d = d.merge(keep, on="nuts", how="inner").merge(z, on="nuts", how="left")
    d["band"] = bands(d.nuts, d.dist_pw_km)
    d = add_vars(d).reset_index(drop=True)
    n_eff = float(d[ALTS].values.sum())
    base = fm.build_spec(["ln_dist", "ln_dens", "pt_habit"])
    alt = lambda v: [(a, v) for a in ALTS[1:]]
    nr = lambda *vs: [("nonrail", v) for v in vs]
    models = {
        "A raw time ratio PT/car (current factor model)": base + alt("r_raw"),
        "B GTT ratio PT/car": base + alt("r_gtt"),
        "C raw time difference PT - car": base + nr("x_raw"),
        "D GTT difference PT - car": base + nr("x_gtt"),
        "D-low GTT difference, low weights": base + nr("x_gtt_low"),
        "D-high GTT difference, high weights": base + nr("x_gtt_high"),
        "E D + GTT x business": base + nr("x_gtt", "x_gtt_bus"),
        "F D + GTT x visitor": base + nr("x_gtt", "x_gtt_vis"),
        "G D + GTT x location band": base + nr("x_gtt", "x_gtt_band1", "x_gtt_band2", "x_gtt_band3"),
        "H components (weights from the data)": base + nr("c_ride", "c_walk", "c_wait", "c_sd", "c_tr", "c_car"),
    }
    rng = np.random.default_rng(fm.SEED); zones = d.nuts.unique(); rng.shuffle(zones); folds = np.array_split(zones, 5)

    def cv(terms):
        e = w = 0.0
        for fz in folds:
            tr, te = d[~d.nuts.isin(fz)], d[d.nuts.isin(fz)]
            b = fit(tr, terms)[0]; Xt, at = design(te, terms)
            obs = te[ALTS].values / te[ALTS].values.sum(axis=1, keepdims=True); wt = te[ALTS].values.sum(axis=1)
            e += np.abs(fm.probs(b, Xt, at) - obs).mean(axis=1) @ wt; w += wt.sum()
        return round(100 * e / w, 2)

    ll_base = fit(d, base)[2]
    res, fits = {}, {}
    for name, terms in models.items():
        b, se, ll = fit(d, terms); fits[name] = (terms, b)
        k_extra = len(terms) - len(base)
        res[name] = {"ll_gain_over_no_time": round(ll - ll_base, 1), "extra_parameters": k_extra,
                     "bic_vs_no_time": round(-2 * (ll - ll_base) + k_extra * np.log(n_eff), 1),
                     "holdout_mae_pp": cv(terms),
                     "time_coefficients": {v: round(float(x), 4) for (a, v), x in zip(terms, b) if a == "nonrail"}}
    hc = res["H components (weights from the data)"]["time_coefficients"]
    if hc["c_ride"] > 0:
        res["H components (weights from the data)"]["implied_weights_vs_ride_minute"] = {
            "walk": round(hc["c_walk"] / hc["c_ride"], 2), "transfer_wait": round(hc["c_wait"] / hc["c_ride"], 2),
            "schedule_delay": round(hc["c_sd"] / hc["c_ride"], 2),
            "transfer_penalty_min": round(10 * hc["c_tr"] / hc["c_ride"], 1),
            "car_minute": round(-hc["c_car"] / hc["c_ride"], 2)}
    else:
        res["H components (weights from the data)"]["implied_weights_vs_ride_minute"] = "ride coefficient not positive: weights not identified"

    # ---- B. effects of measures on the rail share, by purpose x location band
    # in the difference models "PT 10 min faster" and "car 10 min slower" are the same by construction;
    # the ratio model (B) lets them differ. The model that predicts left-out districts best is used.
    gtt_models = ["B GTT ratio PT/car", "D GTT difference PT - car", "E D + GTT x business", "G D + GTT x location band"]
    best = min(gtt_models, key=lambda m: res[m]["holdout_mae_pp"])
    terms, b = fits[best]
    w0 = PARAMS["base"]
    per_tr = lambda col: np.where(d.transfers > 0, d[col] / np.maximum(d.transfers, 1e-9), 0)
    one_less = np.minimum(d.transfers, 1.0)
    scen = {
        "PT 10 min faster on board": {"gtt_pt": d.gtt_pt - 10},
        "one transfer fewer": {"gtt_pt": d.gtt_pt - one_less * (w0["transfer_penalty_min"] + w0["transfer_wait"] * per_tr("transfer_wait")
                                                                + w0["walk"] * per_tr("transfer_walk"))},
        "twice as many trains (schedule delay halved)": {"gtt_pt": d.gtt_pt - w0["schedule_delay"] * d.sd / 2},
        "car 10 min slower (congestion)": {"gtt_car_drive": d.gtt_car_drive + 10},
    }
    X0, a0 = design(d, terms); P0 = fm.probs(b, X0, a0); wt = d[ALTS].values.sum(axis=1)
    eff = {}
    for sname, chg in scen.items():
        d2 = d.copy()
        for c, v in chg.items(): d2[c] = v
        P1 = fm.probs(b, design(add_vars(d2), terms)[0], a0)
        tab = {}
        for pur, pv in (("private", 0.0), ("business", 1.0)):
            for band in BANDS:
                m = (d.business.values == pv) & (d.band.values == band)
                if m.sum() == 0: continue
                tab[f"{pur} | {band}"] = {"rail_pp": round(float(100 * np.average(P1[m, 0] - P0[m, 0], weights=wt[m])), 2),
                                         "gtt_change_min": round(float(np.average((d2.gtt_pt - d2.gtt_car_drive - d.gtt_pt + d.gtt_car_drive)[m], weights=wt[m])), 1),
                                         "base_rail_share": round(float(np.average(P0[m, 0], weights=wt[m])), 3)}
        tab["all"] = {"rail_pp": round(float(100 * np.average(P1[:, 0] - P0[:, 0], weights=wt)), 2)}
        eff[sname] = tab
    # descriptive GTT decomposition by band (passenger-weighted)
    decomp = {}
    for band in BANDS:
        m = d.band.values == band
        if m.sum() == 0: continue
        g = lambda c: round(float(np.average(d[c].values[m], weights=wt[m])), 1)
        decomp[band] = {"districts": int(d.nuts[m].nunique()), "raw_pt_door_to_door": g("raw_median"),
                        "walk_x_weight": round(w0["walk"] * (g("access") + g("egress") + g("transfer_walk")), 1),
                        "ride": g("ride"), "transfer_wait_x_weight": round(w0["transfer_wait"] * g("transfer_wait"), 1),
                        "transfer_penalty": round(w0["transfer_penalty_min"] * g("transfers"), 1),
                        "schedule_delay_x_weight": round(w0["schedule_delay"] * g("sd"), 1), "wte": g("wte"),
                        "gtt_pt": g("gtt_pt"), "car_drive": g("gtt_car_drive"), "gtt_ratio": round(g("gtt_pt") / g("gtt_car_drive"), 2),
                        "trains_per_hour": g("connections_per_h")}
    tod = {}
    for band in BANDS:
        m = d.band.values == band
        if m.sum() == 0: continue
        row = {}
        for win in WINDOWS:
            if f"gtt_pt_{win}" not in d: continue
            ok = m & d[f"gtt_pt_{win}"].notna().values
            if ok.sum() == 0: continue
            g = lambda c: round(float(np.average(d[c].values[ok], weights=wt[ok])), 1)
            row[win] = {"gtt_pt": g(f"gtt_pt_{win}"), "schedule_delay": g(f"sd_{win}"),
                        "raw_pt": g(f"raw_median_{win}"), "trains_per_hour": g(f"connections_per_h_{win}"),
                        "share_cells_no_pt": round(float(np.average(d[f"share_cells_no_pt_{win}"].values[m], weights=wt[m])), 3)}
        tod[band] = row
    out_a = {"districts": int(d.nuts.nunique()), "gtt_by_time_of_day": tod, "n_eff": round(n_eff), "excluded_share_no_pt_above": MAX_NO_PT,
             "models": res, "model_used_for_effects": best, "effects_rail_share": eff, "gtt_decomposition_by_band": decomp}

    # ---- C. Munich MNL with GTT and generalised cost
    import estimate_munich_mnl as mm
    dm, have_tt = mm.load()
    dm = dm.merge(dist, on="nuts", how="left")
    if dm.gtt_pt.isna().any(): print("WARNING: MVV districts without GTT:", dm.loc[dm.gtt_pt.isna(), "nuts"].unique())
    dm = dm.dropna(subset=["gtt_pt"]).reset_index(drop=True)
    raw_t = {a: dm[f"time_{a}"].copy() for a in ALTS}
    gtt_t = {"rail": dm.gtt_pt, "bus_other": dm.gtt_pt, "parked": dm.gtt_parked, "dropoff": dm.gtt_car_drive,
             "taxi": dm.gtt_taxi, "rental": dm.gtt_rental}
    terms_m = mm.spec(True)
    no_time = [t for t in terms_m if t[0] != "time"]

    def mnl(times):
        dd = dm.copy()
        for a in ALTS: dd[f"time_{a}"] = times[a].values
        b, se, ll, X, av = mm.fit(dd, terms_m)
        ll_nt = mm.fit(dd, no_time)[2]
        coef = dict(zip([f"{v}" if a is None else f"{v}:{a}" for v, a in terms_m], b))
        bt, bc, bcb = coef["time"], coef["cost"], coef["cost_business"]
        e = w = 0.0
        for nts in dd.nuts.unique():              # leave one district out
            tr, te = dd[dd.nuts != nts], dd[dd.nuts == nts]
            bb = mm.fit(tr, terms_m)[0]; Xt, at = mm.design(te, terms_m)
            obs = te[ALTS].values / te[ALTS].values.sum(axis=1, keepdims=True); wt_ = te[ALTS].values.sum(axis=1)
            e += np.abs(fm.probs(bb, Xt, at) - obs).mean(axis=1) @ wt_; w += wt_.sum()
        return dd, b, X, av, {"loglik": round(float(ll), 1), "ll_gain_from_time": round(float(ll - ll_nt), 1),
                              "time_coefficient_per_min": round(float(bt), 4),
                              "vot_eur_per_h": {"private": round(float(60 * bt / bc), 1) if bc < 0 else None,
                                                "business": round(float(60 * bt / (bc + bcb)), 1) if bc + bcb < 0 else None},
                              "loo_mae_pp": round(float(100 * e / w), 2)}
    _, _, _, _, r_raw = mnl(raw_t)
    dd, bg, Xg, ag, r_gtt = mnl(gtt_t)
    gc = {}
    for pur, pv in (("private", 0.0), ("business", 1.0)):
        vot = r_gtt["vot_eur_per_h"]["business" if pv else "private"]
        for area, mask in (("Munich city", dd.nuts == "DE212"), ("Rest of MVV", dd.nuts != "DE212")):
            m = (dd.business == pv) & mask & (dd.visitor == 0)
            if m.sum() == 0 or vot is None: continue
            wt_ = dd.loc[m, ALTS].values.sum(axis=1)
            row = {}
            for a in ("rail", "parked", "dropoff", "taxi"):
                cost = np.average(dd.loc[m, f"cost_{a}"], weights=wt_); t = np.average(gtt_t[a][m], weights=wt_)
                row[a] = {"cost_eur": round(float(cost), 2), "gtt_min": round(float(t), 1),
                          "gc_eur": round(float(cost + vot * t / 60), 2)}
            gc[f"{pur} residents | {area}"] = row
    out_c = {"raw_time": r_raw, "gtt": r_gtt, "generalised_cost_residents": gc,
             "_note": "GC = cost per traveller + VOT x GTT / 60; VOT from the GTT model. Rental has no public price and is left out."}

    result = {"part_A_factor_model": out_a, "part_C_munich_mnl": out_c, "parameters": PARAMS}
    os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)
    json.dump(result, open(os.path.join(OUT_DIR, "results", "gtt_model.json"), "w"), indent=2, ensure_ascii=False)
    write_md(result)
    return result


def write_md(r):
    a, c = r["part_A_factor_model"], r["part_C_munich_mnl"]
    L = ["# GTT model results (derived values only)", "",
         f"Bavaria factor model, {a['districts']} districts, effective n {a['n_eff']}.", "",
         "| Model | LL gain over no time | Extra parameters | BIC vs no time | Held-out error (pp) |", "|---|---|---|---|---|"]
    for k, v in a["models"].items():
        L.append(f"| {k} | {v['ll_gain_over_no_time']} | {v['extra_parameters']} | {v['bic_vs_no_time']} | {v['holdout_mae_pp']} |")
    L += ["", f"Implied weights (component model): {a['models']['H components (weights from the data)']['implied_weights_vs_ride_minute']}", "",
          f"## Rail share effects (pp), model: {a['model_used_for_effects']}", ""]
    for s, tab in a["effects_rail_share"].items():
        L.append(f"**{s}**: " + "; ".join(f"{g}: {v['rail_pp']:+.2f}" for g, v in tab.items()))
    L += ["", "## GTT decomposition by location band (minutes, in-vehicle equivalents)", ""]
    for band, v in a["gtt_decomposition_by_band"].items():
        L.append(f"- {band}: " + ", ".join(f"{k} {x}" for k, x in v.items()))
    L += ["", "## PT by time of day (GTT and schedule delay, minutes)", ""]
    for band, v in a.get("gtt_by_time_of_day", {}).items():
        L.append(f"- {band}: " + "; ".join(f"{w}: GTT {x['gtt_pt']}, SD {x['schedule_delay']}, trains/h {x['trains_per_hour']}, no PT {x['share_cells_no_pt']:.0%}" for w, x in v.items()))
    L += ["", "## Munich MNL (MVV area)", "", "| Time measure | LL gain from time | VOT private (EUR/h) | VOT business (EUR/h) | Leave-one-district-out error (pp) |", "|---|---|---|---|---|"]
    for k, lab in (("raw_time", "raw door-to-door time"), ("gtt", "GTT")):
        v = c[k]; L.append(f"| {lab} | {float(v['ll_gain_from_time']):.1f} | {v['vot_eur_per_h']['private']} | {v['vot_eur_per_h']['business']} | {float(v['loo_mae_pp']):.2f} |")
    L.append("")
    for g, v in c["generalised_cost_residents"].items():
        L.append(f"- {g}: " + ", ".join(f"{m} GC {x['gc_eur']} EUR (cost {x['cost_eur']}, GTT {x['gtt_min']} min)" for m, x in v.items()))
    open(os.path.join(OUT_DIR, "results", "gtt_model.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    dist, diag = part1()
    if "--part1" not in sys.argv:
        r = part2(dist)
        r["part1_diagnostics"] = diag
        json.dump(r, open(os.path.join(OUT_DIR, "results", "gtt_model.json"), "w"), indent=2, ensure_ascii=False)
        print(open(os.path.join(OUT_DIR, "results", "gtt_model.md")).read())
