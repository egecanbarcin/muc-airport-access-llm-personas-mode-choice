"""
Build the prompts for the LLM persona test.

Runs LOCALLY. Uses FMG only to know which districts belong to each FMG zone
group (a classification, no survey answers). Everything written to
factor_model/llm/inputs/ is public: persona cards (no observed shares) and
travel times / costs from r5r and public tariffs. These files are what is sent
to the LLMs through OpenRouter.

Conditions
  A  persona card only: the model must rely on its own idea of the trip
  B  persona card + a table of the options with time and cost
     (only personas whose districts all lie in the MVV area, where fares are
     verified: Munich city and the surrounding Munich-region districts)
Scenarios (condition B only). "Check" = what the LLM answer is compared with.
  Level of service (check: Munich MNL)
    base             as today
    rail_delay_10    S-Bahn running about 10 min late today (e.g. signal failure)
    rail_delay_30    major disruption: S-Bahn about 30 min late, some trains cancelled
    parking_10       parking fee +10 EUR per traveller (residents only)
    parking_plus20   airport parking fees +20 % (residents only)
    parking_online   parking at FMG's online pre-booking price, -44 % (7 days economy 59.99 instead of 107 EUR; residents only)
    dropoff_fee_5    kerbside fee 5 EUR per car for drop-off
    one_change_less  a direct train: one change fewer (Erdinger Ringschluss type)
    trains_x2        trains run twice as often
  Situations
    early_flight     flight about 06:30, leave home 04:00-05:00 (r5r early window)
                     check: FMG hourly mode shares Q1 2026 (hourly S-Bahn shares; values in the private repo)
    closure          planned closure, replacement buses to the airport (+25 min, +1 change)
                     check: partial only - FMG quarters around the 2026 closures (trend included)
    unreliable       S-Bahn as unreliable as in October 2025 (1 in 5 late, 1 in 11 cancelled)
                     check: direction only (no observed mode split)
    arena_event      evening flight while a 20,000-visitor concert starts at the planned MUCcc arena
                     (figures from the MUCcc traffic study, 20.01.2025, case 2027 without relief measures)
                     check: direction only (arena not yet open)
    arena_relief     same, with the study's relief concept (extra S-Bahn train, ÜFEX stop at Besucherpark)
                     check: direction only; compared with arena_event
    oktoberfest      during Oktoberfest: crowded S-Bahn in the city, busier city roads
                     check: direction only

Usage: python3 factor_model/llm/build_llm_inputs.py
"""
import json, os, sys
import numpy as np, pandas as pd

LLM = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(LLM)
sys.path.insert(0, HERE)
import estimate_factor_model as fm
import estimate_munich_mnl as mm

OUT = os.path.join(LLM, "inputs")
SHORT2ZONE = {"munich city": "Munich (city)", "munich region": "Munich region – surrounding districts",
              "üfex corridor": "ÜFEX corridor (Landshut/Regensburg)", "rest of bavaria": "Rest of Bavaria",
              "baden-württemberg": "Baden-Württemberg", "other german states": "Other German states", "abroad": "Abroad"}
OPTION_TEXT = {
    "rail": "Train: S-Bahn (S1 or S8) or regional train / airport express (ÜFEX)",
    "bus_other": "Bus: Lufthansa Express Bus or another bus",
    "parked": "Drive own car and park it at the airport for the whole trip",
    "dropoff": "Be dropped off by car (by family, a friend or a colleague, who then drives back)",
    "taxi": "Taxi or ride-hailing (for example Uber)",
    "rental": "Rental car or car-sharing car, returned at the airport",
}


def zone_of_nuts():
    f = pd.read_excel(fm.FMG_FILE, sheet_name="3_Zones_detail", header=5).dropna(subset=["NUTS code", "Zone group"])
    return f.groupby("Zone group")["NUTS code"].apply(lambda s: sorted(set(s))).to_dict()


def los_table(nuts_list, business):
    """Population-weighted public level of service for the districts of a persona (all must be MVV)."""
    z = pd.read_csv(fm.PUBLIC_FILE).set_index("nuts")
    tt = pd.read_csv(fm.TT_FILE).set_index("nuts")
    acc = pd.read_csv(os.path.join(HERE, "data_public", "district_airport_rail_access.csv")).set_index("nuts")
    g = pd.read_csv(os.path.join(HERE, "data_public", "district_gtt.csv")).set_index("nuts")   # r5r trip parts (public)
    zn = mm.ZONES.set_index("nuts"); C = mm.COSTS
    fuel = C["fuel"]["eur_per_litre"] * C["fuel"]["litres_per_100km"] / 100
    rows = []
    for n in nuts_list:
        km = z.loc[n, "dist_pw_km"] * C["road_km_factor"]["value"]
        rows.append({"pop": z.loc[n, "pop"], "t_pt": tt.loc[n, "tt_pt"], "t_car": tt.loc[n, "tt_car"],
                     "changes": max(tt.loc[n, "n_rides"] - 1, 0), "trains_h": acc.loc[n, "trains_per_h_nearest_within_3km"],
                     "fare": mm.rail_fare(zn.loc[n, "mvv_zone_estimate"], zn.loc[n, "route_via_zone_M"]),
                     "fuel_one_way": fuel * km, "taxi": mm.taxi_fare(km, n == "DE212"), "city": n == "DE212",
                     "t_pt_early": g.loc[n, "raw_median_early"], "trains_h_early": g.loc[n, "connections_per_h_early"],
                     "save_change": (g.loc[n, "transfer_wait"] + g.loc[n, "transfer_walk"]) / max(g.loc[n, "transfers"], 1e-9) if g.loc[n, "transfers"] > 0 else 0,
                     "save_freq": g.loc[n, "sd"] / 2})
    r = pd.DataFrame(rows); w = r["pop"]
    m = lambda c: float(np.average(r[c], weights=w))
    park = C["parking"]["business_eur"] if business else C["parking"]["private_eur"]
    occ = C["persons_per_vehicle"]["business"] if business else C["persons_per_vehicle"]["private"]
    return {"t_pt": m("t_pt"), "t_car": m("t_car"), "changes": m("changes"), "trains_h": m("trains_h"),
            "fare": m("fare"), "fuel_one_way": m("fuel_one_way"), "taxi": m("taxi"), "parking": park,
            "parking_stay": "2 days in a terminal car park" if business else "7 days in an economy car park",
            "occupancy": occ, "city_only": bool(r.city.all()),
            "t_pt_early": m("t_pt_early"), "trains_h_early": m("trains_h_early"), "save_change": m("save_change"), "save_freq": m("save_freq")}


SITUATION = {
    "early_flight": "The flight leaves at about 06:30, so the passenger has to leave home between 04:00 and 05:00.",
    "closure": "This week there is planned construction work: no S-Bahn or regional trains run to the airport; replacement buses run from Neufahrn, Ismaning and Freising to the airport.",
    "unreliable": "In recent weeks the S-Bahn has been unreliable: about 1 in 5 trains was at least 6 minutes late and about 1 in 11 trains was cancelled.",
    "arena_event": "The flight leaves at about 21:30, on a weekday. That evening a concert with 20,000 visitors starts at 20:00 in the new event hall next to the airport; most visitors arrive between 18:00 and 20:00.",
    "arena_relief": "The flight leaves at about 21:30, on a weekday. That evening a concert with 20,000 visitors starts at 20:00 in the new event hall next to the airport; most visitors arrive between 18:00 and 20:00. An extra S-Bahn train runs for the concert, and the concert visitors get off one stop before the terminal.",
    "rail_delay_10": "Today the S-Bahn to the airport is running about 10 minutes late because of a signal failure.",
    "rail_delay_30": "Today there is a major disruption on the S-Bahn to the airport: trains are about 30 minutes late and some are cancelled.",
    "oktoberfest": "The trip is during Oktoberfest in Munich.",
}


def option_lines(alts, L, scen):
    t_pt, ch_n, tph, t_car = L["t_pt"], L["changes"], L["trains_h"], L["t_car"]
    park = L["parking"] + (round(10 * L["occupancy"]) if scen == "parking_10" else 0)
    if scen == "parking_plus20": park = L["parking"] * 1.20
    if scen == "parking_online": park = L["parking"] * 0.56
    rail_note = car_note = drop_note = ""
    if scen == "rail_delay_10": t_pt += 10; rail_note = " Today about 10 min late."
    if scen == "rail_delay_30": t_pt += 30; rail_note = " Today about 30 min late, some trains cancelled."
    if scen == "early_flight": t_pt, tph = L["t_pt_early"], L["trains_h_early"]
    if scen == "one_change_less" and ch_n >= 0.5: t_pt -= L["save_change"]; ch_n -= 1
    if scen == "trains_x2": t_pt -= L["save_freq"]; tph *= 2
    if scen == "closure": t_pt += 25; ch_n += 1; rail_note = " This week only with a replacement bus for the last part to the airport."
    if scen == "unreliable": rail_note = " Recently often late or cancelled."
    if scen == "arena_event": rail_note = " Between 18:00 and 20:00 the S8 from the city is crowded with concert visitors (about three quarters of all places taken, more than planners recommend)."; t_car += 15; car_note = " Roads around the airport (B 301, A 92 exits) are congested in the evening peak and by concert traffic (time includes about 15 min extra)."
    if scen == "arena_relief": rail_note = " An extra train runs for the concert, so the S-Bahn is busy but you can get on with luggage."; t_car += 15; car_note = " Roads around the airport (B 301, A 92 exits) are congested in the evening peak and by concert traffic (time includes about 15 min extra)."
    if scen == "oktoberfest": rail_note = " S-Bahn trains through central Munich are very crowded." if L["city_only"] else " S-Bahn trains through central Munich are often crowded."; t_car += 10 if L["city_only"] else 5; car_note = " City roads are busier than usual."
    if scen == "dropoff_fee_5": drop_note = " The airport charges a kerbside fee of 5 EUR per car for drop-off."
    ch = "no change" if ch_n < 0.5 else ("usually 1 change" if ch_n < 1.5 else "usually 2 changes")
    freq = f", about {tph:.0f} trains per hour from the nearest station with a direct airport train" if tph >= 1 else (", less than 1 train per hour" if scen == "early_flight" else "")
    txt = {
        "rail": f"{OPTION_TEXT['rail']}. About {t_pt:.0f} min door to door including walking and waiting, {ch}{freq}. Ticket {L['fare']:.2f} EUR per person.{rail_note}",
        "bus_other": (f"{OPTION_TEXT['bus_other']}. Lufthansa Express Bus from Munich main station or Schwabing, 13.00 EUR per person; door to door similar to the train."
                      if L["city_only"] else f"{OPTION_TEXT['bus_other']}. Regional bus, door to door similar to or longer than the train; MVV ticket as for the train."),
        "parked": f"{OPTION_TEXT['parked']}. About {t_car:.0f} min driving, plus about 10 min from the car park to the terminal. Parking {park:.0f} EUR ({L['parking_stay']}), fuel about {L['fuel_one_way']:.0f} EUR.{car_note}",
        "dropoff": f"{OPTION_TEXT['dropoff']}. About {t_car:.0f} min driving, to the terminal door. No parking fee; the driver has to drive back.{drop_note}{car_note}",
        "taxi": f"{OPTION_TEXT['taxi']}. About {t_car:.0f} min, to the terminal door. About {L['taxi']:.0f} EUR for the whole car.{car_note}",
        "rental": f"{OPTION_TEXT['rental']}. About {t_car:.0f} min driving plus about 15 min to return the car. Price depends on the provider.{car_note}",
    }
    if scen == "dropoff_fee_5": txt["dropoff"] = txt["dropoff"].replace(" No parking fee;", "")
    if scen == "parking_plus20" and "parked" in txt: txt["parked"] += " Parking fees were raised by 20 % this year."
    if scen == "parking_online" and "parked" in txt: txt["parked"] += " Price when booked online in advance."
    return {a: txt[a] for a in alts}


SCENARIOS = ["base", "rail_delay_10", "rail_delay_30", "parking_10", "parking_plus20", "parking_online", "dropoff_fee_5", "one_change_less", "trains_x2",
             "early_flight", "closure", "unreliable", "arena_event", "arena_relief", "oktoberfest"]
RESIDENT_ONLY = {"parking_10", "parking_plus20", "parking_online"}


def main():
    os.makedirs(OUT, exist_ok=True)
    zones = zone_of_nuts()
    P = pd.read_csv(os.path.join(HERE, "data_derived_fmg", "personas_fmg.csv"))
    P["card"] = (P.card.str.replace("lives in the region and starts a trip, and starts the trip to the airport",
                                    "lives in the region and is starting a trip. The trip to the airport starts", regex=False)
                       .str.replace("after a stay in the region, and starts the trip to the airport",
                                    "after a stay in the region. The trip to the airport starts", regex=False))
    mvv = set(mm.ZONES.nuts)
    pub, prompts = [], []
    for _, p in P.iterrows():
        purpose, trav = p.persona.split(",")[0].split()
        business = purpose.lower() == "business"; visitor = trav.lower() == "visitor"
        zl = [SHORT2ZONE[s.strip().lower()] for s in p.persona.split(",", 1)[1].split("+")]
        nuts = sorted(set(sum([zones.get(zg, []) for zg in zl], [])))
        alts = [a for a in fm.ALTS if not (visitor and a == "parked")]
        in_mvv = bool(nuts) and all(n in mvv for n in nuts)
        pub.append({"id": p.id, "persona": p.persona, "business": int(business), "visitor": int(visitor),
                    "zone_groups": " + ".join(zl), "districts": " ".join(nuts), "condition_B": int(in_mvv), "card": p.card})
        prompts.append({"prompt_id": f"{p.id}|A|base", "persona": p.id, "condition": "A", "scenario": "base",
                        "card": p.card, "options": {a: OPTION_TEXT[a] for a in alts}})
        if in_mvv:
            L = los_table(nuts, business)
            for scen in SCENARIOS:
                if visitor and scen in RESIDENT_ONLY: continue
                prompts.append({"prompt_id": f"{p.id}|B|{scen}", "persona": p.id, "condition": "B", "scenario": scen,
                                "card": p.card, "situation": SITUATION.get(scen, ""), "options": option_lines(alts, L, scen)})
    pd.DataFrame(pub).to_csv(os.path.join(OUT, "personas_public.csv"), index=False)
    with open(os.path.join(OUT, "prompts.jsonl"), "w", encoding="utf-8") as f:
        for r in prompts: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(pub)} personas, {len(prompts)} prompts ({sum(r['condition'] == 'B' for r in prompts)} with times and costs) -> {OUT}")


if __name__ == "__main__":
    main()
