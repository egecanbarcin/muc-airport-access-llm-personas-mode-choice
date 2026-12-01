"""
Compare the LLM answers with the FMG survey and the Munich MNL.

Runs LOCALLY (needs data_derived_fmg/personas_fmg.csv). Writes derived results
only: factor_model/results/llm_eval.json and llm_eval.md

1. Reproduction (scenario base): LLM mode shares per persona vs FMG shares.
   Mean absolute error over the 6 modes, in pp, passenger-weighted over personas.
   Benchmark "naive": every persona gets the overall FMG shares (an LLM that
   knows nothing about the persona). An LLM is useful only if it beats it.
2. Reaction (condition B): change in rail share when the train is 10 min faster,
   and in parked-car share when parking costs +10 EUR per traveller, vs the
   Munich MNL; direction right? size ratio LLM / MNL.
3. Answer quality: share of unreadable answers; position bias (how often the
   option shown first is chosen, vs 1 / number of options).

Usage: python3 factor_model/llm/evaluate_llm.py
"""
import json, os
import numpy as np, pandas as pd

LLM = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(LLM)
ALTS = ["rail", "parked", "dropoff", "taxi", "rental", "bus_other"]


def shares(g):
    if g.elicit.iloc[0] == "choice":
        m = [r["mode"] for r in g.parsed if r]
        return pd.Series({a: m.count(a) / len(m) if m else np.nan for a in ALTS})
    s = [r["shares"] for r in g.parsed if r]
    return pd.Series({a: np.mean([x.get(a, 0) for x in s]) if s else np.nan for a in ALTS})


def _ref():
    """Reference values: Munich MNL (GTT) scenarios and FMG time-of-day shares (derived files, local)."""
    ref = {}
    f = os.path.join(HERE, "results", "gtt_mnl_scenarios.json")
    if os.path.exists(f):
        e = json.load(open(f))["effects_rail_pp"]
        ref = {"rail_delay_10": ("rail", e["S-Bahn 10 min late"]["all MVV"]) if "S-Bahn 10 min late" in e else None,
               "rail_delay_30": ("rail", e["S-Bahn 30 min late (major disruption)"]["all MVV"]) if "S-Bahn 30 min late (major disruption)" in e else None,
               "one_change_less": ("rail", e["one change fewer"]["all MVV"]),
               "trains_x2": ("rail", e["twice as many trains (schedule delay halved)"]["all MVV"])}
        for scen, key in (("parking_plus20", "parking fee +20 %"), ("parking_online", "parking fee -44 % (online pre-booking price)")):
            if key in e: ref[scen] = ("parked", e[key]["parked | residents MVV"])
        ref = {k: v for k, v in ref.items() if v}
        if "drop-off kerbside fee 5 EUR per car" in e:
            ref["dropoff_fee_5"] = ("dropoff", e["drop-off kerbside fee 5 EUR per car"]["dropoff | all MVV"])
    g = os.path.join(HERE, "data_derived_fmg", "derived_fmg_aggregates.json")
    if os.path.exists(g):
        rows = json.load(open(g))["hourly_mode_shares_q1_2026_pct"]["rows"]
        early = [r["sbahn"] for r in rows if r["h"] == 5]; day = [r["sbahn"] for r in rows]
        if early: ref["early_flight"] = ("rail_ratio", round(early[0] / np.mean(day), 2))
    return ref


EXPECT = {"closure": ("partial: FMG quarters around the 2026 closures (trend included)", -1),
          "unreliable": ("direction only", -1), "arena_event": ("direction only", -1), "oktoberfest": ("direction only", -1),
          "rail_delay_10": ("Munich MNL (GTT); lower bound, a real delay adds the risk of missing the flight", -1),
          "rail_delay_30": ("Munich MNL (GTT); lower bound", -1),
          "arena_relief": ("direction only; rail should be higher than in arena_event", -1), "one_change_less": ("Munich MNL (GTT)", 1), "trains_x2": ("Munich MNL (GTT)", 1),
          "dropoff_fee_5": ("Munich MNL", -1), "early_flight": ("FMG hourly shares Q1 2026", -1), "parking_10": ("Munich MNL (per persona above)", -1),
          "parking_plus20": ("Munich MNL (residents)", -1), "parking_online": ("Munich MNL (residents)", 1)}


def situations(S, P):
    """Passenger-weighted change vs base per mode, for every condition-B scenario."""
    ref = _ref(); res = {}
    if ("B", "base") not in S.index.droplevel(2): return res
    base = S.loc[("B", "base")]
    for scen in sorted(set(S.loc["B"].index.get_level_values(0)) - {"base"}):
        x = S.loc[("B", scen)]; ids = [i for i in x.index if i in base.index and i in P.index]
        w = P.loc[ids, "weight"]
        ch = {a: round(float(100 * np.average((x.loc[ids, a] - base.loc[ids, a]).fillna(0), weights=w)), 2) for a in ALTS}
        check, sign = EXPECT.get(scen, ("direction only", -1))
        mode = "dropoff" if scen == "dropoff_fee_5" else ("parked" if scen.startswith("parking") else "rail")
        r = {"personas": len(ids), "change_pp": ch, "check": check, "direction_ok": bool(np.sign(ch[mode]) == sign)}
        if scen in ref:
            kind, v = ref[scen]
            if kind == "rail_ratio":
                llm_ratio = float(np.average(x.loc[ids, "rail"], weights=w) / np.average(base.loc[ids, "rail"], weights=w))
                r["reference"] = f"rail share early / daytime: LLM {llm_ratio:.2f} vs FMG {v:.2f} (S-Bahn at 05:00 vs day)"
            else:
                r["reference"] = f"{kind} {v:+.2f} pp (LLM {ch[kind]:+.2f}, ratio {ch[kind] / v:.1f})" if v else f"{kind} {v}"
        res[scen] = r
    return res


def main():
    ans = pd.DataFrame([json.loads(l) for l in open(os.path.join(LLM, "outputs", "answers.jsonl"), encoding="utf-8")])
    ans = ans[~ans.model.isin(["mistralai/mistral-large-4-0"])]   # returned only empty answers (30 Nov)
    # one answer per call: if a call was repeated, keep the readable (else the last) answer
    ans["_ok"] = ans.parsed.notna()
    ans = ans.sort_values("_ok").drop_duplicates(["model", "prompt_id", "elicit", "draw"], keep="last").drop(columns="_ok")
    P = pd.read_csv(os.path.join(HERE, "data_derived_fmg", "personas_fmg.csv")).set_index("id")
    obs = P[[f"share_{a}" for a in ALTS]].rename(columns=lambda c: c[6:])
    overall = obs.mul(P.weight, axis=0).sum() / P.weight.sum()
    out = {"answer_quality": {}, "reproduction": {}, "reaction": {}}
    for (m, el), g in ans.groupby(["model", "elicit"]):
        k = f"{m} | {el}"
        ok = g.parsed.notna()
        q = {"calls": int(len(g)), "unreadable_share": round(float(1 - ok.mean()), 3)}
        if el == "choice":
            first = [r["mode"] == o[0] for r, o in zip(g.parsed[ok], g.order[ok])]
            nopt = np.mean([len(o) for o in g.order[ok]])
            q.update({"first_option_chosen": round(float(np.mean(first)), 3), "if_no_position_bias": round(float(1 / nopt), 3)})
        out["answer_quality"][k] = q
        S = g.groupby(["condition", "scenario", "persona"]).apply(shares)
        for cond in sorted(g.condition.unique()):
            if (cond, "base") not in S.index.droplevel(2): continue
            s = S.loc[(cond, "base")]
            ids = [i for i in s.index if i in obs.index]; w = P.loc[ids, "weight"]
            mae = (s.loc[ids] - obs.loc[ids]).abs().mean(axis=1) * 100
            naive = (obs.loc[ids] - overall).abs().mean(axis=1) * 100
            out["reproduction"][f"{k} | condition {cond}"] = {
                "personas": len(ids), "mae_pp": round(float(np.average(mae, weights=w)), 2),
                "naive_mae_pp": round(float(np.average(naive, weights=w)), 2),
                "beats_naive": bool(np.average(mae, weights=w) < np.average(naive, weights=w)),
                "by_persona_mae_pp": {i: round(float(v), 1) for i, v in mae.items()}}
        if "B" in g.condition.unique():
            r = {}
            for scen, mode, col in (("rail_10min", "rail", "rail_pp_rail10_mnl"), ("parking_10", "parked", "parked_pp_parking10_mnl")):
                if ("B", scen) not in S.index.droplevel(2): continue
                d = (S.loc[("B", scen)][mode] - S.loc[("B", "base")][mode]) * 100
                for i, v in d.dropna().items():
                    mnl = P.loc[i, col]
                    r.setdefault(scen, {})[i] = {"llm_pp": round(float(v), 2), "mnl_pp": float(mnl),
                                                 "same_direction": bool(np.sign(v) == np.sign(mnl)),
                                                 "ratio_llm_to_mnl": round(float(v / mnl), 2) if mnl else None}
            out["reaction"][k] = r
        out.setdefault("situations", {})[k] = situations(S, P)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "llm_eval.json"), "w"), indent=2)
    L = ["# LLM persona test: evaluation (derived values only)", "", "| Model, elicitation, condition | Personas | MAE (pp) | Naive MAE (pp) | Beats naive |", "|---|---|---|---|---|"]
    for k, v in out["reproduction"].items():
        L.append(f"| {k} | {v['personas']} | {v['mae_pp']} | {v['naive_mae_pp']} | {v['beats_naive']} |")
    L += ["", "## Reactions (condition B)", ""]
    for k, v in out["reaction"].items():
        for scen, t in v.items():
            L.append(f"- {k}, {scen}: " + "; ".join(f"{i} LLM {x['llm_pp']:+.1f} vs MNL {x['mnl_pp']:+.1f}" for i, x in t.items()))
    L += ["", "## Measures and situations (condition B, passenger-weighted change vs base, pp)", "",
          "| Model | Scenario | Rail | Parked | Drop-off | Taxi | Check | Reference | Direction as expected |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in out.get("situations", {}).items():
        for scen, x in v.items():
            c = x["change_pp"]
            L.append(f"| {k} | {scen} | {c['rail']:+.1f} | {c['parked']:+.1f} | {c['dropoff']:+.1f} | {c['taxi']:+.1f} | {x['check']} | {x.get('reference', '')} | {x['direction_ok']} |")
    L += ["", "## Answer quality", ""] + [f"- {k}: {v}" for k, v in out["answer_quality"].items()]
    open(os.path.join(HERE, "results", "llm_eval.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
