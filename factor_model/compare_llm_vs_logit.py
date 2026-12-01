"""
Compare LLM answers with the FMG data and the logit (Stage B evaluation).

Runs LOCALLY. Reads the LLM mean predictions of one run, the FMG zone data
(Bavaria) and the public zone variables. Writes only derived results to
results/llm_runs/<run>/comparison.json and comparison.md.

Two comparisons, as agreed:
 1. Shares (levels): weighted mean absolute error (pp) of each source of
    predictions against the FMG observed shares, on the same district x segment
    cells, next to simple benchmarks and the sampling-noise floor.
 2. Factor effects: the same logit is fitted to the LLM answers (same cells,
    same weights). Its effects and factor ranking are compared with the logit
    fitted to the FMG data: same sign? size ratio? same order?

Usage: python3 factor_model/compare_llm_vs_logit.py --run main [--min-pax 20000]
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimate_factor_model as fm   # same data loading and the same logit
from scipy.stats import spearmanr

ALTS = fm.ALTS

def wmae(pred, obs, w):
    return float(100 * (np.abs(pred - obs).mean(axis=1) @ w) / w.sum())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot")
    ap.add_argument("--min-pax", type=float, default=20000, help="cells with fewer passengers are left out of the level scores")
    ap.add_argument("--sim", type=int, default=200, help="simulations for the noise floor")
    args = ap.parse_args()
    run_dir = os.path.join(fm.HERE, "results", "llm_runs", args.run)
    llm = pd.read_csv(os.path.join(run_dir, "llm_mean_predictions.csv"))

    d, zone_vars = fm.load(r"DE2")                       # Bavaria: same area as the cards
    d["key"] = d.nuts + "_" + np.where(d.business == 1, "B", "P") + "_" + np.where(d.visitor == 1, "V", "R")
    N = d[ALTS].values; tot = N.sum(axis=1); obs = N / tot[:, None]
    big = tot * fm.PAX_PER_INTERVIEW >= args.min_pax
    out = {"run": args.run, "cells_all": int(len(d)), "cells_scored": int(big.sum()),
           "min_pax_for_scoring": args.min_pax, "zone_vars": zone_vars}

    # ---------- benchmarks for the levels (all on the same scored cells)
    w = tot[big]; o = obs[big]
    seg = d.groupby(["business", "visitor"])[ALTS].sum(); seg = seg.div(seg.sum(axis=1), axis=0)
    seg_pred = seg.loc[list(zip(d.business, d.visitor))].values
    const = N.sum(axis=0) / N.sum()
    const_r = np.tile(const, (len(d), 1)); vis = d.visitor.values == 1          # visitors cannot park
    const_r[vis, ALTS.index("parked")] = 0; const_r = const_r / const_r.sum(axis=1, keepdims=True)
    # logit predictions for each cell from 5-fold cross-validation (district held out)
    terms = fm.build_spec(zone_vars); cvpred = np.zeros_like(obs)
    rng = np.random.default_rng(fm.SEED); zones = d.nuts.unique(); rng.shuffle(zones)
    for f in np.array_split(zones, 5):
        te = d.nuts.isin(f).values
        b = fm.fit(d[~te], terms)[0]; X, av = fm.design(d[te], terms); cvpred[te] = fm.probs(b, X, av)
    # noise floor: error of a re-drawn survey with the same (approximate) interviews per cell
    rng = np.random.default_rng(1); sims = []
    for _ in range(args.sim):
        draw = np.array([rng.multinomial(max(int(round(n)), 1), p) / max(int(round(n)), 1) for n, p in zip(w, o)])
        sims.append(wmae(draw, o, w))
    levels = {"noise floor (re-drawn survey)": round(float(np.mean(sims)), 2),
              "constant: overall shares": round(wmae(const_r[big], o, w), 2),
              "segment only: purpose x resident/visitor": round(wmae(seg_pred[big], o, w), 2),
              "logit with zone factors (held-out districts)": round(wmae(cvpred[big], o, w), 2)}

    # ---------- observed logit on the cells that every model answered
    effects, importance = {}, {}
    obs_res = fm.analyse(d, zone_vars, cv=False)
    for model, g in llm.groupby("model"):
        dist = g[g.condition == "district"].set_index("card_id")
        ctrl = g[g.condition == "control"].set_index("card_id")
        have = d.key.isin(dist.index).values
        pred = np.full_like(obs, np.nan); pred[have] = dist.loc[d.key[have], ALTS].values
        sc = big & have
        levels[f"LLM {model}: district cards"] = round(wmae(pred[sc], obs[sc], tot[sc]), 2)
        if len(ctrl):
            ckey = "CONTROL_" + np.where(d.business == 1, "B", "P") + "_" + np.where(d.visitor == 1, "V", "R")
            cp = ctrl.reindex(ckey)[ALTS].values
            ok = sc & ~np.isnan(cp).any(axis=1)
            levels[f"LLM {model}: segment-only control cards"] = round(wmae(cp[ok], obs[ok], tot[ok]), 2)
        # same logit on the LLM answers: same cells, same weights (pseudo-counts = LLM shares x observed total)
        dl = d[have].copy(); dl[ALTS] = pred[have] * tot[have][:, None]
        do = d[have].copy()
        r_llm = fm.analyse(dl, zone_vars, cv=False); r_obs = fm.analyse(do, zone_vars, cv=False)
        rows = []
        for lab, eo in r_obs["effects_residents_pp"].items():
            el = r_llm["effects_residents_pp"][lab]
            for a in ALTS:
                rows.append({"effect": lab, "mode": a, "observed_pp": eo[a], "llm_pp": el[a],
                             "same_sign": bool(np.sign(eo[a]) == np.sign(el[a])),
                             "ratio": round(el[a] / eo[a], 2) if abs(eo[a]) >= 0.5 else None})
        t = pd.DataFrame(rows); clear = t[t.observed_pp.abs() >= 1.0]
        fi_o = {k: v["share_pct"] for k, v in r_obs["factor_importance"].items()}
        fi_l = {k: v["share_pct"] for k, v in r_llm["factor_importance"].items()}
        ks = list(fi_o)
        effects[model] = {"sign_agreement_clear_effects": round(float(clear.same_sign.mean()), 2) if len(clear) else None,
                          "n_clear_effects": int(len(clear)),
                          "median_size_ratio_clear_effects": round(float(clear.ratio.dropna().median()), 2) if len(clear) else None,
                          "table": rows}
        importance[model] = {"observed_share_pct": fi_o, "llm_share_pct": fi_l,
                             "spearman": round(float(spearmanr([fi_o[k] for k in ks], [fi_l[k] for k in ks]).statistic), 2)}

    base = levels["constant: overall shares"]
    out["levels_wmae_pp"] = levels
    out["skill_vs_constant"] = {k: round(1 - v / base, 2) for k, v in levels.items()}
    out["effects"] = effects; out["factor_importance"] = importance
    out["observed_logit_bavaria"] = {"factor_importance": obs_res["factor_importance"],
                                     "effects_residents_pp": obs_res["effects_residents_pp"]}
    with open(os.path.join(run_dir, "comparison.json"), "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)

    L = [f"# LLM vs logit vs FMG data: run '{args.run}' (derived results only)\n",
         f"Scored cells: {out['cells_scored']} of {out['cells_all']} (district x purpose x resident/visitor, "
         f">= {args.min_pax:,.0f} passengers).\n",
         "## 1. Shares: weighted mean absolute error (pp), lower is better\n",
         "| source | error (pp) | skill vs constant |", "|---|---|---|"]
    L += [f"| {k} | {v} | {out['skill_vs_constant'][k]} |" for k, v in levels.items()]
    L += ["\nSkill > 0 = better than giving every cell the overall shares. The noise floor is the error a second survey "
          "of the same size would have; nothing can be expected to beat it.\n",
          "## 2. Factor effects: same logit fitted to LLM answers vs FMG data\n",
          "| model | sign agreement (clear effects) | median size ratio | factor ranking (Spearman) |", "|---|---|---|---|"]
    L += [f"| {m} | {e['sign_agreement_clear_effects']} (n={e['n_clear_effects']}) | {e['median_size_ratio_clear_effects']} | "
          f"{importance[m]['spearman']} |" for m, e in effects.items()]
    L += ["\nClear effect = observed effect of at least 1 pp. Size ratio = LLM effect / observed effect (1 = same size, "
          "< 1 too weak, > 1 too strong).\n"]
    for m, e in effects.items():
        L += [f"### {m}: main effects on residents (pp)\n", "| effect | mode | observed | LLM |", "|---|---|---|---|"]
        L += [f"| {r['effect']} | {r['mode']} | {r['observed_pp']} | {r['llm_pp']} |" for r in e["table"] if abs(r["observed_pp"]) >= 1.0]
        L += [""]
    with open(os.path.join(run_dir, "comparison.md"), "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))

if __name__ == "__main__":
    main()
