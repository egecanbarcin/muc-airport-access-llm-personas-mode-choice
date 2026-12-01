"""
Statistically tested passenger personas for MUC access mode choice.

Runs LOCALLY (reads the FMG zone table). Writes derived results only:
  factor_model/results/personas_fmg.json and .md
  factor_model/data_derived_fmg/personas_fmg.csv     (seminar NDA)

Idea
----
FMG is the only source with a JOINT distribution of access mode by
trip purpose x traveller type (resident / visitor) x origin. MiD gives
only one-attribute national marginals (23 cards), which must not be
multiplied into joint people. Personas are therefore built from FMG cells
and tested, then described with public facts (distance, r5r times).

Steps
1. Candidate cells: 2 purposes x 2 traveller types x 7 origin zone groups
   (FMG overview sheet 3_Zones_detail, 2024) = 28 cells.
2. Effective sample size per cell: passengers / 650 (pax per interview)
   / 1.5 (design effect). Assumptions, stated in the output.
3. Does each dimension matter? Stratified chi-square test of the
   6-mode distribution (sum of stratum chi-squares) and the
   passenger-weighted Cramer's V.
4. Merge origin groups inside each purpose x traveller-type segment
   (agglomerative, neighbouring origin bands only, ordered by distance
   from MUC): the two most similar neighbours are merged while their
   difference is not practically meaningful (Cramer's V < 0.10) or not
   significant at Bonferroni-adjusted alpha; cells with n_eff < 100
   are always merged into their most similar neighbour.
5. Each final persona: weight (share of passengers), n_eff, observed
   shares, distance to the nearest other persona (Cramer's V), and
   model scenarios:
     Munich MNL (MVV area personas only): S-Bahn 10 min faster,
     parking +10 EUR, car modes 10 min slower. The Bavaria factor model is
     not used for scenarios: its time-ratio term also carries urban
     structure, so it overstates time effects.
"""
import json, os, sys, itertools
import numpy as np, pandas as pd
from scipy.stats import chi2
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import estimate_factor_model as fm
import estimate_munich_mnl as mm

ALTS = fm.ALTS
PAX_PER_INTERVIEW, DEFF, V_MIN, N_MIN, ALPHA = 650.0, 1.5, 0.10, 100.0, 0.05
ZONE_ORDER = ["Munich (city)", "Munich region – surrounding districts", "ÜFEX corridor (Landshut/Regensburg)",
              "Rest of Bavaria", "Baden-Württemberg", "Other German states", "Abroad"]
SHORT = {"Munich (city)": "Munich city", "Munich region – surrounding districts": "Munich region",
         "ÜFEX corridor (Landshut/Regensburg)": "ÜFEX corridor", "Rest of Bavaria": "rest of Bavaria",
         "Baden-Württemberg": "Baden-Württemberg", "Other German states": "other German states", "Abroad": "abroad"}
ORIGIN_TEXT = {"Munich (city)": "starts the trip to the airport in the city of Munich",
               "Munich region – surrounding districts": "starts in one of the districts around Munich (Dachau, Ebersberg, Erding, Freising, Fürstenfeldbruck, Landsberg, Munich district, Starnberg)",
               "ÜFEX corridor (Landshut/Regensburg)": "starts in Landshut or Regensburg (city or district), on the direct airport train line",
               "Rest of Bavaria": "starts elsewhere in Bavaria",
               "Baden-Württemberg": "starts in Baden-Württemberg",
               "Other German states": "starts in another German state",
               "Abroad": "starts outside Germany"}


def load_cells():
    f = pd.read_excel(fm.FMG_FILE, sheet_name="3_Zones_detail", header=5)
    f = f.dropna(subset=["NUTS code", "Purpose"])
    rows = pd.DataFrame({"nuts": f["NUTS code"].values, "zone": f["Zone group"].values,
                         "business": (f["Purpose"] == "Business").astype(int).values,
                         "visitor": (f["Traveller type"] == "Visitor").astype(int).values})
    for a, cols in fm.FMG_COLS.items():
        rows[a] = f[cols].sum(axis=1).values
    return rows


def chi2_test(M):
    """M: groups x modes counts (effective). Returns chi2, df, p, Cramer's V."""
    M = M[:, M.sum(axis=0) > 0]; M = M[M.sum(axis=1) > 0]
    n = M.sum(); E = M.sum(axis=1, keepdims=True) * M.sum(axis=0, keepdims=True) / n
    x = float(((M - E) ** 2 / np.where(E > 0, E, 1)).sum()); df = (M.shape[0] - 1) * (M.shape[1] - 1)
    v = np.sqrt(x / (n * max(1, min(M.shape) - 1))) if n > 0 else 0.0
    return x, df, float(chi2.sf(x, df)) if df > 0 else 1.0, float(v)


def main():
    raw = load_cells()
    seg = raw.groupby(["business", "visitor", "zone"])[ALTS].sum().reset_index()
    total_pax = seg[ALTS].values.sum()
    eff = lambda pax: pax / PAX_PER_INTERVIEW / DEFF

    # 3. does each dimension matter (stratified by the other two)?
    tests = {}
    for dim, others in [("business", ["visitor", "zone"]), ("visitor", ["business", "zone"]), ("zone", ["business", "visitor"])]:
        X, DF, vs, ws = 0.0, 0, [], []
        for _, g in seg.groupby(others):
            if g[dim].nunique() < 2: continue
            x, df, p, v = chi2_test(eff(g[ALTS].values.astype(float)))
            X += x; DF += df; vs.append(v); ws.append(g[ALTS].values.sum())
        tests[{"business": "trip purpose", "visitor": "traveller type (resident/visitor)", "zone": "origin zone group"}[dim]] = {
            "chi2": round(X, 1), "df": DF, "p_value": float(chi2.sf(X, DF)), "cramers_v_weighted": round(float(np.average(vs, weights=ws)), 3)}

    # 4. merge origin groups inside each purpose x traveller-type segment
    personas = []
    for (b, vis), g in seg.groupby(["business", "visitor"]):
        groups = [[z] for z in ZONE_ORDER if z in set(g.zone)]
        cnt = lambda zs: g[g.zone.isin(zs)][ALTS].values.sum(axis=0).astype(float)
        merges = []
        while len(groups) > 1:
            k = len(groups)
            # only neighbouring origin bands may merge (ordered by distance from MUC), as in ordinal CHAID
            pairs = [(i, i + 1) for i in range(k - 1)]
            stat = {pr: chi2_test(eff(np.vstack([cnt(groups[pr[0]]), cnt(groups[pr[1]])]))) for pr in pairs}
            smalls = [i for i in range(k) if eff(cnt(groups[i]).sum()) < N_MIN]
            if smalls:
                i = smalls[0]
                cand = [pr for pr in pairs if i in pr]
                pr = min(cand, key=lambda q: stat[q][3]); reason = f"n_eff < {N_MIN:.0f}"
            else:
                pr = min(pairs, key=lambda q: stat[q][3]); x, df, pv, v = stat[pr]
                if v >= V_MIN and pv < ALPHA / len(pairs): break
                reason = f"Cramer's V {v:.3f} < {V_MIN}" if v < V_MIN else f"p {pv:.3g} not significant"
            i, j = pr
            merges.append({"merged": [SHORT[z] for z in groups[i]] + [SHORT[z] for z in groups[j]],
                           "cramers_v": round(stat[pr][3], 3), "reason": reason})
            groups[i] = groups[i] + groups[j]; del groups[j]
        for zs in groups:
            c = cnt(zs)
            personas.append({"business": int(b), "visitor": int(vis), "zones": zs, "pax": float(c.sum()),
                             "n_eff": round(float(eff(c.sum()))), "shares": {a: round(float(x / c.sum()), 4) for a, x in zip(ALTS, c)},
                             "merge_log": merges})

    # 5. names, weights, distinctiveness
    for k, p in enumerate(personas, 1):
        purpose = "Business" if p["business"] else "Private"
        ttype = "visitor" if p["visitor"] else "resident"
        p["id"] = f"P{k:02d}"
        p["name"] = f"{purpose} {ttype}, {' + '.join(SHORT[z] for z in p['zones'])}"
        p["weight"] = round(p["pax"] / total_pax, 4)
        others = [q for q in personas if q is not p]
        p["nearest"] = min(((q, chi2_test(eff(np.vstack([[p["shares"][a] * p["pax"] for a in ALTS],
                                                         [q["shares"][a] * q["pax"] for a in ALTS]])))[3]) for q in others),
                           key=lambda t: t[1])
        p["card"] = (f"The passenger travels for {'business' if p['business'] else 'a private purpose (for example holiday or visiting friends or relatives)'}, "
                     f"{'is a visitor returning home after a stay in the region' if p['visitor'] else 'lives in the region and starts a trip'}, and "
                     + " or ".join(ORIGIN_TEXT[z] for z in p["zones"]) + ". Other characteristics are unspecified.")
    for p in personas:
        q, v = p.pop("nearest"); p["nearest_persona"] = q["id"]; p["cramers_v_to_nearest"] = round(v, 3)

    # scenarios: Munich MNL (MVV area) and Bavaria factor model
    zone_of = raw.drop_duplicates("nuts").set_index("nuts").zone
    d, _ = mm.load(); terms = mm.spec(True)
    b, se, ll, X, avail = mm.fit(d, terms); P0 = fm.probs(b, X, avail)
    def mnl_shift(mod):
        d2 = d.copy(); mod(d2); return fm.probs(b, mm.design(d2, terms)[0], avail)
    sc_mnl = {"S-Bahn/rail 10 min faster": mnl_shift(lambda x: x.__setitem__("time_rail", x.time_rail - 10)),
              "parking +10 EUR per traveller": mnl_shift(lambda x: x.__setitem__("cost_parked", x.cost_parked + 10)),
              "car modes 10 min slower": mnl_shift(lambda x: [x.__setitem__(f"time_{a}", x[f"time_{a}"] + 10) for a in ["parked", "dropoff", "taxi", "rental"]])}
    w_mnl = d[ALTS].values.sum(axis=1); z_mnl = d.nuts.map(zone_of).values
    for p in personas:
        sel = (d.business.values == p["business"]) & (d.visitor.values == p["visitor"]) & np.isin(z_mnl, p["zones"])
        sc = {}
        if sel.sum() and w_mnl[sel].sum() / p["pax"] * PAX_PER_INTERVIEW > 0.5:   # persona mostly inside the MVV model area
            for name, P1 in sc_mnl.items():
                sc[f"Munich MNL: {name}"] = {a: round(float(100 * np.average(P1[sel, j] - P0[sel, j], weights=w_mnl[sel])), 2) for j, a in enumerate(ALTS)}
        p["scenarios_pp"] = sc
        p["zones"] = [SHORT[z] for z in p["zones"]]; del p["pax"]

    res = {"_about": "Derived results only. Personas = FMG 2024 cells (purpose x traveller type x origin zone group), merged where not meaningfully different.",
           "assumptions": {"pax_per_interview": PAX_PER_INTERVIEW, "design_effect": DEFF, "cramers_v_min": V_MIN,
                           "n_eff_min": N_MIN, "alpha_bonferroni": ALPHA, "modes": ALTS},
           "dimension_tests": tests, "n_personas": len(personas), "personas": personas}
    out = os.path.join(HERE, "results", "personas_fmg.json")
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    rows = [{"id": p["id"], "persona": p["name"], "weight": p["weight"], "n_eff": p["n_eff"],
             **{f"share_{a}": p["shares"][a] for a in ALTS}, "nearest": p["nearest_persona"], "v_nearest": p["cramers_v_to_nearest"],
             "rail_pp_rail10_mnl": p["scenarios_pp"].get("Munich MNL: S-Bahn/rail 10 min faster", {}).get("rail"),
             "parked_pp_parking10_mnl": p["scenarios_pp"].get("Munich MNL: parking +10 EUR per traveller", {}).get("parked"),
             "card": p["card"]} for p in personas]
    os.makedirs(os.path.join(HERE, "data_derived_fmg"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "data_derived_fmg", "personas_fmg.csv"), index=False)
    L = ["# FMG personas (derived results only)\n", "## Does each dimension matter?\n", "| dimension | chi2 | df | p | weighted Cramer's V |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['chi2']} | {v['df']} | {v['p_value']:.2g} | {v['cramers_v_weighted']} |" for k, v in tests.items()]
    L += ["\n## Personas\n", "| id | persona | weight | n_eff | rail | parked | dropoff | taxi | rental | bus/other | V to nearest |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {p['id']} | {p['name']} | {p['weight']:.1%} | {p['n_eff']} | " + " | ".join(f"{p['shares'][a]:.0%}" for a in ALTS) + f" | {p['cramers_v_to_nearest']} ({p['nearest_persona']}) |" for p in personas]
    open(os.path.join(HERE, "results", "personas_fmg.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    for p in personas: print(p["id"], p["scenarios_pp"].keys() and {k: v.get("rail") for k, v in p["scenarios_pp"].items()})
    print(json.dumps({p["id"]: p["merge_log"] for p in personas}, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
