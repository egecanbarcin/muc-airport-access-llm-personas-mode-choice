"""
Do combinations of factors matter? Likelihood-ratio tests of interactions.

Runs LOCALLY (FMG data). Writes derived results only:
  factor_model/results/factor_combinations.json and .md

A. Categorical model on FMG zone-group cells (2 purposes x 2 traveller types
   x 7 origin groups = 28 cells, 6 modes). Main-effects MNL vs models with
   purpose x origin, traveller type x origin, purpose x traveller type and the
   three-way combination. Each block is tested by a likelihood-ratio (LR) test.
B. Bavaria factor model (district cells): does the effect of distance,
   PT/car time ratio, density or PT habit differ between business and private
   travellers, or between residents and visitors? LR test plus 5-fold
   cross-validated prediction error with and without the interaction.
C. Munich MNL: does the value of time differ by purpose and traveller type?

Sample size: counts are passengers / 650 (pax per interview) / 1.5 (design
effect). Because p-values depend on this assumed n, every test also reports
the p-value at half that sample and the BIC change, which penalises extra
parameters by ln(n).
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import chi2
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import estimate_factor_model as fm
import estimate_munich_mnl as mm

ALTS = fm.ALTS
PPI, DEFF = 650.0, 1.5
ZONES = ["Munich (city)", "Munich region – surrounding districts", "ÜFEX corridor (Landshut/Regensburg)",
         "Rest of Bavaria", "Baden-Württemberg", "Other German states", "Abroad"]
SHORT = ["Munich city", "Munich region", "ÜFEX corridor", "Rest of Bavaria", "Baden-Württemberg", "Other German states", "Abroad"]


def lr_row(name, ll_small, ll_big, df, n_eff, k_tests):
    lr = 2 * (ll_big - ll_small)
    return {"test": name, "LR_chi2": round(lr, 1), "df": int(df), "p_value": float(chi2.sf(lr, df)),
            "p_value_half_sample": float(chi2.sf(lr / 2, df)),
            "delta_BIC": round(-lr + df * np.log(n_eff), 1),
            "significant_bonferroni": bool(chi2.sf(lr, df) < 0.05 / k_tests),
            "robust_half_sample": bool(chi2.sf(lr / 2, df) < 0.05 / k_tests),
            "BIC_prefers_combination": bool(-lr + df * np.log(n_eff) < 0)}


def fit_terms(d, terms):
    X, avail = fm.design(d, terms); N = d[ALTS].values
    b, se, ll = fm.mle(X, avail, N)
    return b, se, ll, X, avail, N


def part_a():
    f = pd.read_excel(fm.FMG_FILE, sheet_name="3_Zones_detail", header=5).dropna(subset=["NUTS code", "Purpose"])
    rows = pd.DataFrame({"zone": f["Zone group"].values, "business": (f["Purpose"] == "Business").astype(float).values,
                         "visitor": (f["Traveller type"] == "Visitor").astype(float).values})
    for a, cols in fm.FMG_COLS.items():
        rows[a] = f[cols].sum(axis=1).values / PPI / DEFF
    d = rows.groupby(["business", "visitor", "zone"])[ALTS].sum().reset_index()
    d["nuts"] = d.zone
    blocks = {"main": [], "PxT": [], "PxO": [], "TxO": [], "PxTxO": []}
    d["bv"] = d.business * d.visitor
    for k in range(1, 7):
        z = (d.zone == ZONES[k]).astype(float)
        d[f"z{k}"] = z; d[f"bz{k}"] = d.business * z; d[f"vz{k}"] = d.visitor * z; d[f"bvz{k}"] = d.bv * z
    for a in ALTS[1:]:
        blocks["main"] += [(a, "const"), (a, "business")] + ([(a, "visitor")] if a != "parked" else []) + [(a, f"z{k}") for k in range(1, 7)]
        blocks["PxO"] += [(a, f"bz{k}") for k in range(1, 7)]
        if a != "parked":
            blocks["PxT"].append((a, "bv"))
            blocks["TxO"] += [(a, f"vz{k}") for k in range(1, 7)]
            blocks["PxTxO"] += [(a, f"bvz{k}") for k in range(1, 7)]
    n_eff = float(d[ALTS].values.sum())
    const = [(a, "const") for a in ALTS[1:]]
    ll = lambda t: fit_terms(d, t)[2]
    ll_c, ll_m = ll(const), ll(blocks["main"])
    two = blocks["main"] + blocks["PxT"] + blocks["PxO"] + blocks["TxO"]
    ll_2, ll_s = ll(two), ll(two + blocks["PxTxO"])
    names = {"PxT": "purpose x traveller type", "PxO": "purpose x origin", "TxO": "traveller type x origin"}
    tests = [lr_row("main effects (purpose + traveller type + origin) vs constants", ll_c, ll_m, len(blocks["main"]) - len(const), n_eff, 8)]
    for b, nm in names.items():
        tests.append(lr_row(f"+ {nm} (added to main effects)", ll_m, ll(blocks["main"] + blocks[b]), len(blocks[b]), n_eff, 8))
    for b, nm in names.items():
        rest = [x for x in two if x not in blocks[b]]
        tests.append(lr_row(f"{nm}, given the other two combinations", ll(rest), ll_2, len(blocks[b]), n_eff, 8))
    tests.append(lr_row("purpose x traveller type x origin (three-way)", ll_2, ll_s, len(blocks["PxTxO"]), n_eff, 8))
    explained = {"constants only": round(ll_c, 1), "main effects": round(ll_m, 1), "all two-way combinations": round(ll_2, 1), "saturated": round(ll_s, 1)}
    gain = ll_s - ll_c
    share = {"main effects": round(100 * (ll_m - ll_c) / gain, 1), "two-way combinations": round(100 * (ll_2 - ll_m) / gain, 1),
             "three-way combination": round(100 * (ll_s - ll_2) / gain, 1)}
    # interpretable pattern: rail share by purpose x origin, residents and visitors
    pat = []
    for vis in (0.0, 1.0):
        for k, z in enumerate(ZONES):
            r = {}
            for b in (0.0, 1.0):
                c = d[(d.business == b) & (d.visitor == vis) & (d.zone == z)][ALTS].values.sum(axis=0)
                r["business" if b else "private"] = {"rail": float(c[0] / c.sum()), "car": float((c[1] + c[2]) / c.sum()), "n_eff": round(float(c.sum()))}
            pat.append({"traveller": "visitor" if vis else "resident", "origin": SHORT[k], **r})
    return {"n_eff": round(n_eff), "loglik": explained, "share_of_explained_LL_pct": share, "tests": tests, "rail_by_purpose_origin": pat}


def part_b():
    d, zv = fm.load("DE2")
    d[ALTS] = d[ALTS] / DEFF
    base = fm.build_spec(zv)
    n_eff = float(d[ALTS].values.sum())
    b0, _, ll0, X0, a0, N0 = fit_terms(d, base)
    labels = {"tt_ratio": "PT/car time ratio", "ln_dist": "distance", "ln_dens": "settlement density", "pt_habit": "everyday PT habit"}
    rng = np.random.default_rng(fm.SEED); zones = d.nuts.unique(); rng.shuffle(zones); folds = np.array_split(zones, 5)
    def cv(terms):
        e, w = 0.0, 0.0
        for fz in folds:
            tr, te = d[~d.nuts.isin(fz)], d[d.nuts.isin(fz)]
            b = fit_terms(tr, terms)[0]; Xt, at = fm.design(te, terms)
            obs = te[ALTS].values / te[ALTS].values.sum(axis=1, keepdims=True); wt = te[ALTS].values.sum(axis=1)
            e += np.abs(fm.probs(b, Xt, at) - obs).mean(axis=1) @ wt; w += wt.sum()
        return round(100 * e / w, 2)
    mae0 = cv(base)
    out = []
    for v in zv:
        for who, col in [("purpose", "business"), ("traveller type", "visitor")]:
            name = f"{col}_x_{v}"; d[name] = d[col] * d[v]
            extra = [(a, name) for a in ALTS[1:] if not (col == "visitor" and a == "parked")]
            b1, _, ll1, X1, a1, _ = fit_terms(d, base + extra)
            row = lr_row(f"{labels[v]} x {who}", ll0, ll1, len(extra), n_eff, 2 * len(zv))
            row["cv_mae_pp_without"] = mae0; row["cv_mae_pp_with"] = cv(base + extra)
            # effect on rail share of +step in v, for the two groups (residents unless testing traveller type)
            step = {"tt_ratio": 0.25, "ln_dist": np.log(1.5), "ln_dens": np.log(2), "pt_habit": 0.3}[v]
            eff = {}
            for g in (0.0, 1.0):
                dd = d[d[col] == g] if col == "visitor" else d[(d[col] == g) & (d.visitor == 0)]
                Xa, aa = fm.design(dd, base + extra); P = fm.probs(b1, Xa, aa)
                d2 = dd.copy(); d2[v] = d2[v] + step; d2[name] = d2[col] * d2[v]
                P2 = fm.probs(b1, fm.design(d2, base + extra)[0], aa); w = dd[ALTS].values.sum(axis=1)
                eff[("business" if g else "private") if col == "business" else ("visitor" if g else "resident")] = round(float(100 * np.average(P2[:, 0] - P[:, 0], weights=w)), 2)
            row["rail_effect_pp_by_group"] = {"change": {"tt_ratio": "ratio +0.25", "ln_dist": "distance x1.5", "ln_dens": "density x2", "pt_habit": "+3 pp PT habit"}[v], **eff}
            out.append(row)
    return {"n_eff": round(n_eff), "cv_mae_pp_main_model": mae0, "tests": out}


def part_c():
    d, _ = mm.load()
    d[ALTS] = d[ALTS] / DEFF
    terms = mm.spec(True); X, avail = mm.design(d, terms); N = d[ALTS].values
    b0, s0, ll0 = fm.mle(X, avail, N)
    n_eff = float(N.sum())
    def add(cols):
        Xe = np.concatenate([X] + [np.stack([d[f"time_{a}"].values * d[c].values for a in ALTS], axis=1)[:, :, None] for c in cols], axis=2)
        return fm.mle(Xe, avail, N)
    res = {"n_eff": round(n_eff), "tests": []}
    k = {t: i for i, t in enumerate(terms)}
    bc, bcb, bt = b0[k[("cost", None)]], b0[k[("cost_business", None)]], b0[k[("time", None)]]
    for cols, nm in [(["business"], "time x business"), (["visitor"], "time x visitor"), (["business", "visitor"], "time x business and time x visitor")]:
        b1, s1, ll1 = add(cols)
        row = lr_row(nm, ll0, ll1, len(cols), n_eff, 3)
        res["tests"].append(row)
        if len(cols) == 2:
            t_b, t_v = b1[-2], b1[-1]; bc1, bcb1, bt1 = b1[k[("cost", None)]], b1[k[("cost_business", None)]], b1[k[("time", None)]]
            vot = lambda tt, cc: round(float(60 * tt / cc), 1) if cc < 0 and tt < 0 else None
            res["value_of_time_by_segment_eur_h"] = {
                "private resident": vot(bt1, bc1), "private visitor": vot(bt1 + t_v, bc1),
                "business resident": vot(bt1 + t_b, bc1 + bcb1), "business visitor": vot(bt1 + t_b + t_v, bc1 + bcb1)}
            res["interaction_t_values"] = {"time x business": round(float(t_b / s1[-2]), 1), "time x visitor": round(float(t_v / s1[-1]), 1)}
    res["value_of_time_common_eur_h"] = {"private": round(float(60 * bt / bc), 1), "business": round(float(60 * bt / (bc + bcb)), 1)}
    return res


def main():
    res = {"_about": "Derived results only. LR tests of factor combinations; n = passengers/650/1.5.",
           "A_categorical_zone_groups": part_a(), "B_bavaria_interactions": part_b(), "C_munich_value_of_time": part_c()}
    out = os.path.join(HERE, "results", "factor_combinations.json")
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    for part in ["A_categorical_zone_groups", "B_bavaria_interactions", "C_munich_value_of_time"]:
        print("=====", part)
        r = res[part]
        for t in r["tests"]:
            print(f"{t['test'][:58]:58s} LR {t['LR_chi2']:8.1f} df {t['df']:3d} p {t['p_value']:.2g} p_half {t['p_value_half_sample']:.2g} dBIC {t['delta_BIC']:8.1f}",
                  ("cv %.2f->%.2f" % (t['cv_mae_pp_without'], t['cv_mae_pp_with'])) if 'cv_mae_pp_with' in t else "", t.get("rail_effect_pp_by_group", ""))
        for k in ["loglik", "share_of_explained_LL_pct", "value_of_time_by_segment_eur_h", "interaction_t_values", "value_of_time_common_eur_h"]:
            if k in r: print(k, r[k])
    for p in res["A_categorical_zone_groups"]["rail_by_purpose_origin"]:
        print(p["traveller"], p["origin"], {g: (round(p[g]["rail"], 3), p[g]["n_eff"]) for g in ("private", "business")})


if __name__ == "__main__":
    main()
