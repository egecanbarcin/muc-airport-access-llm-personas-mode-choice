"""
Factor model for MUC access mode choice (Stage A, version 0).

Runs LOCALLY on your own machine. It reads the FMG zone data and the public
zone variables, estimates an aggregate multinomial logit (MNL) and writes
ONLY derived results (coefficients, factor importance, effects, fit) to
factor_model/results/. No FMG source rows are printed or saved.

Unit: origin district x purpose x traveller type (FMG 2024 NUTS file,
via sheet 3_Zones_detail of the overview workbook). Mode counts are
expanded passengers; they are divided by PAX_PER_INTERVIEW to get
pseudo-interview counts, so standard errors are only rough.

Version 0 uses zone variables that are available now (distance, settlement
density, everyday public transport share from MiD). When the r5r travel
times exist, add them in ZONE_VARS / the utility functions (marked TODO).

Usage (from the project folder):
    python3 factor_model/estimate_factor_model.py          # Bavaria + Baden-Wuerttemberg
    python3 factor_model/estimate_factor_model.py "DE2"    # Bavaria only (same area as r5r and the LLM test)
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FMG_FILE = os.path.join(ROOT, "source_material", "FMG_MUC_FILTERDATA_Access_ModalSplit_Overview_final.xlsx")
PUBLIC_FILE = os.path.join(HERE, "data_public", "zones_public.csv")
TT_FILE = os.path.join(HERE, "data_public", "district_travel_times.csv")   # optional, from r5r
OUT = os.path.join(HERE, "results")
PAX_PER_INTERVIEW = 650.0   # rough expansion factor (FMG: ~30,000 interviews/yr)
SEED = 1

ALTS = ["rail", "parked", "dropoff", "taxi", "rental", "bus_other"]   # rail = reference
FMG_COLS = {
    "rail": ["S-Bahn (pax)", "ÜFEX regional train (pax)"],
    "parked": ["Car – parked at airport (pax)", "Car – off-airport park & ride (pax)", "Car – other parking locations (pax)"],
    "dropoff": ["Car – dropped off (pax)"],
    "taxi": ["Taxi & ride-hailing (pax)"],
    "rental": ["Rental car & car sharing (pax)"],
    "bus_other": ["Bus & transfer services (pax)", "Other (pax)"],
}

# ---------------------------------------------------------------- data
def load(region=r"DE[12]"):
    """region: regex on NUTS code, e.g. r"DE2" = Bavaria only."""
    f = pd.read_excel(FMG_FILE, sheet_name="3_Zones_detail", header=5).iloc[:, :18]
    f = f.dropna(subset=["NUTS code"])
    rec = pd.DataFrame({"nuts": f["NUTS code"], "business": (f["Purpose"] == "Business").astype(float),
                        "visitor": (f["Traveller type"] == "Visitor").astype(float)})
    for a, cols in FMG_COLS.items():
        rec[a] = f[cols].sum(axis=1).values / PAX_PER_INTERVIEW
    z = pd.read_csv(PUBLIC_FILE)
    z = z[z.nuts.str.match(region)]       # default: Bavaria + Baden-Wuerttemberg (district level)
    z["ln_dist"] = np.log(z.dist_pw_km)
    z["ln_dens"] = np.log(z.density_settled)
    z["pt_habit"] = z.mid_pt_share_trips / 10.0          # per 10 pp of everyday trips by PT
    zone_vars = ["ln_dist", "ln_dens", "pt_habit"]
    if os.path.exists(TT_FILE):                          # TODO when r5r is done
        tt = pd.read_csv(TT_FILE)                        # expected columns: nuts, tt_pt, tt_car
        z = z.merge(tt, on="nuts", how="left")
        z["tt_ratio"] = z.tt_pt / z.tt_car
        zone_vars.append("tt_ratio")
    d = rec.merge(z[["nuts"] + zone_vars], on="nuts", how="inner")
    d = d.dropna(subset=zone_vars)                       # e.g. districts outside the r5r network
    d = d[d[ALTS].sum(axis=1) > 0].reset_index(drop=True)
    for v in zone_vars:                                  # centre, so constants describe an average zone
        d[v] = d[v] - np.average(d[v], weights=d[ALTS].sum(axis=1))
    return d, zone_vars

# ---------------------------------------------------------------- model
def build_spec(zone_vars, drop=()):
    """List of (alt, variable) terms; rail is the reference (utility 0)."""
    terms = []
    for a in ALTS[1:]:
        terms.append((a, "const"))
        if "purpose" not in drop: terms.append((a, "business"))
        if "traveller" not in drop and a != "parked": terms.append((a, "visitor"))
        for v in zone_vars:
            if v not in drop: terms.append((a, v))
    return terms

def design(d, terms):
    X = np.zeros((len(d), len(ALTS), len(terms)))
    for k, (a, v) in enumerate(terms):
        j = ALTS.index(a)
        X[:, j, k] = 1.0 if v == "const" else d[v].values
    avail = np.ones((len(d), len(ALTS)))
    avail[:, ALTS.index("parked")] = 1 - d.visitor.values     # visitors have no own car to park
    return X, avail

def negll(b, X, avail, N):
    V = X @ b
    V = np.where(avail > 0, V, -1e9)
    V = V - V.max(axis=1, keepdims=True)
    lse = np.log(np.exp(V).sum(axis=1, keepdims=True))
    logP = V - lse
    P = np.exp(logP)
    ll = (N * np.where(avail > 0, logP, 0)).sum()
    g = np.einsum("rj,rjk->k", N - N.sum(axis=1, keepdims=True) * P, X)
    return -ll, -g

def hessian(b, X, avail, N):
    """Exact Hessian of the negative MNL log-likelihood (positive definite when identified)."""
    V = np.where(avail > 0, X @ b, -1e9); V = V - V.max(axis=1, keepdims=True)
    P = np.exp(V); P = P / P.sum(axis=1, keepdims=True)
    D = X - np.einsum("rj,rjk->rk", P, X)[:, None, :]
    return np.einsum("r,rj,rjk,rjl->kl", N.sum(axis=1), P, D, D)

def mle(X, avail, N, b0=None):
    """BFGS to get close, then Newton steps with the exact Hessian until the gradient is ~0."""
    k = X.shape[2]
    r = minimize(negll, np.zeros(k) if b0 is None else b0, args=(X, avail, N), jac=True, method="BFGS",
                 options={"maxiter": 5000, "gtol": 1e-6})
    b = r.x
    for _ in range(50):
        f, g = negll(b, X, avail, N)
        if np.abs(g).max() < 1e-6: break
        b = b - np.linalg.solve(hessian(b, X, avail, N), g)
    f, g = negll(b, X, avail, N)
    if np.abs(g).max() > 1e-3:
        print(f"WARNING: not converged (max gradient {np.abs(g).max():.2e})")
    H = hessian(b, X, avail, N)
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(H)), 0, None))
    return b, se, -f

def fit(d, terms):
    X, avail = design(d, terms); N = d[ALTS].values
    b, se, ll = mle(X, avail, N)
    return b, se, ll, X, avail, N

def probs(b, X, avail):
    V = np.where(avail > 0, X @ b, -1e9); V = V - V.max(axis=1, keepdims=True)
    P = np.exp(V); return P / P.sum(axis=1, keepdims=True)

# ---------------------------------------------------------------- analysis
LABELS = {"ln_dist": "distance to MUC", "ln_dens": "settlement density", "pt_habit": "everyday PT habit (MiD)",
          "tt_ratio": "PT/car travel-time ratio (r5r)"}
EFFECTS = [("ln_dist", np.log(1.5), "distance x1.5"), ("ln_dens", np.log(2), "density x2"),
           ("pt_habit", 0.3, "+3 pp everyday PT share (about 1 SD)"), ("tt_ratio", 0.25, "PT/car time ratio +0.25")]

def analyse(d, zone_vars, cv=True):
    """Fit the model on d (mode counts in columns ALTS) and return derived results only."""
    N = d[ALTS].values; n_tot = N.sum()
    terms = build_spec(zone_vars)
    b, se, ll, X, avail, _ = fit(d, terms)
    _, _, ll0, *_ = fit(d, build_spec([], drop=("purpose", "traveller")))   # constants only
    res = {"records": int(len(d)), "zones": int(d.nuts.nunique()),
           "pseudo_interviews": round(float(n_tot), 0), "loglik": round(ll, 1), "loglik_constants_only": round(ll0, 1),
           "rho2_vs_constants": round(1 - ll / ll0, 3), "zone_vars": zone_vars}
    res["coefficients"] = [{"alt": a, "var": v, "beta": round(float(x), 3), "se": round(float(s), 3),
                            "t": round(float(x / s), 1) if s > 0 else None} for (a, v), x, s in zip(terms, b, se)]
    # factor importance: loss of fit when a factor group is removed
    groups = {"purpose (business/private)": ("purpose",), "traveller type (resident/visitor)": ("traveller",)}
    for v in zone_vars: groups[LABELS[v]] = (v,)
    imp = {g: ll - fit(d, build_spec(zone_vars, drop=drop))[2] for g, drop in groups.items()}
    tot = sum(imp.values())
    res["factor_importance"] = {g: {"loglik_loss": round(v, 1), "share_pct": round(100 * v / tot, 1)} for g, v in
                                sorted(imp.items(), key=lambda t: -t[1])}
    # average effects on shares (pp), residents only, weighted by passengers
    P = probs(b, X, avail); w = N.sum(axis=1) * (1 - d.visitor.values)
    eff = {}
    for v, step, lab in EFFECTS:
        if v not in zone_vars: continue
        d2 = d.copy(); d2[v] = d2[v] + step
        P2 = probs(b, design(d2, terms)[0], avail)
        eff[lab] = {a: round(float(100 * np.average(P2[:, j] - P[:, j], weights=w)), 2) for j, a in enumerate(ALTS)}
    d2 = d.copy(); d2["business"] = 1.0; d3 = d.copy(); d3["business"] = 0.0
    P2 = probs(b, design(d2, terms)[0], avail); P3 = probs(b, design(d3, terms)[0], avail)
    eff["business instead of private"] = {a: round(float(100 * np.average(P2[:, j] - P3[:, j], weights=w)), 2)
                                          for j, a in enumerate(ALTS)}
    res["effects_residents_pp"] = eff
    if cv:   # out-of-sample check: 5-fold by zone, model vs segment-only model
        rng = np.random.default_rng(SEED); zones = d.nuts.unique(); rng.shuffle(zones)
        mae_m, mae_s, wts = [], [], []
        seg_terms = build_spec([])
        for f in np.array_split(zones, 5):
            tr, te = d[~d.nuts.isin(f)], d[d.nuts.isin(f)]
            bm = fit(tr, terms)[0]; bs = fit(tr, seg_terms)[0]
            Xt, at = design(te, terms); Xs, _ = design(te, seg_terms)
            obs = te[ALTS].values / te[ALTS].values.sum(axis=1, keepdims=True)
            wt = te[ALTS].values.sum(axis=1)
            mae_m.append(np.abs(probs(bm, Xt, at) - obs).mean(axis=1) @ wt)
            mae_s.append(np.abs(probs(bs, Xs, at) - obs).mean(axis=1) @ wt)
            wts.append(wt.sum())
        res["holdout_mae_pp"] = {"with_zone_factors": round(100 * sum(mae_m) / sum(wts), 2),
                                 "segment_only": round(100 * sum(mae_s) / sum(wts), 2)}
    return res

def report(res, title):
    lines = [f"# {title} (derived results only)\n",
             f"Records {res['records']} in {res['zones']} districts; rho2 vs constants-only {res['rho2_vs_constants']}.\n",
             "## Factor importance (share of log-likelihood loss when the factor is removed)\n"]
    lines += [f"- {g}: {v['share_pct']}%" for g, v in res["factor_importance"].items()]
    lines += ["\n## Average effects on residents' mode shares (percentage points)\n",
              "| change | " + " | ".join(ALTS) + " |", "|---" * (len(ALTS) + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(str(round(v[a], 1)) for a in ALTS) + " |"
              for k, v in res["effects_residents_pp"].items()]
    if "holdout_mae_pp" in res:
        lines += [f"\n## Held-out districts (5-fold): mean absolute error {res['holdout_mae_pp']['with_zone_factors']} pp "
                  f"with zone factors vs {res['holdout_mae_pp']['segment_only']} pp with segment only.\n"]
    return "\n".join(lines)

# ---------------------------------------------------------------- main
def main():
    region = sys.argv[1] if len(sys.argv) > 1 else r"DE[12]"
    os.makedirs(OUT, exist_ok=True)
    d, zone_vars = load(region)
    res = analyse(d, zone_vars)
    res["region"] = region
    name = "factor_model_v1" if "tt_ratio" in zone_vars else "factor_model_v0"
    with open(os.path.join(OUT, name + ".json"), "w") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    text = report(res, "Factor model " + name[-2:])
    with open(os.path.join(OUT, name + ".md"), "w") as fh:
        fh.write(text)
    print(text)

if __name__ == "__main__":
    main()
