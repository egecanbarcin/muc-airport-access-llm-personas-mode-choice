"""
Weights of the three r5r departure windows, from the FMG typical-week flight plans.

Runs LOCALLY (FMG airside data in source_material/Airside/). Writes derived
shares only: factor_model/data_derived_fmg/gtt_window_weights.json

Departing passengers per flight hour (passenger flights, take-offs, average
day of the typical week, summer 2026 and winter 2026/27 averaged). A passenger
is assumed to leave home 2.5 h before the flight (arrive about 2 h before,
plus the access trip), so flight hour h -> leaving home around h - 2.5:
  early     window 04:00-05:00 : flights 05-07 (leave home before ~05:00)
  morning   window 08:00-09:00 : flights 08-12
  afternoon window 12:00-13:00 : flights 13 and later (stands for the rest of the day)
Note: counts include transfer passengers, who do not use the access system.
"""
import json, os
import pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(HERE), "source_material", "Airside")
FILES = {"summer_2026": "Report typ Woche Sommer 2026 draft 3.xlsx", "winter_2026_27": "Report typ Woche Winter 26_27 draft 3.xlsx"}
LEAD_H = 2.5

def window(h):
    return "early" if h <= 7 else ("morning" if h <= 12 else "afternoon")

prof = {}
for season, f in FILES.items():
    d = pd.concat(pd.read_excel(os.path.join(SRC, f), sheet_name=None).values(), ignore_index=True)
    d = d[(d.LS == "S") & (d.FLA != "LF")]                      # take-offs, passenger flights
    d["PAX"] = pd.to_numeric(d.PAX, errors="coerce").fillna(0)
    h = pd.to_numeric(d.STT.astype(str).str.extract(r"^\s*(\d{1,2}):")[0], errors="coerce")   # "05:15" or "05:15:00"
    assert h.notna().mean() > 0.95, "flight times not read"
    p = d.groupby(h).PAX.sum(); prof[season] = p / p.sum()
p = pd.DataFrame(prof).fillna(0).mean(axis=1)
w = {k: sum(v for h, v in p.items() if window(h) == k) for k in ("early", "morning", "afternoon")}
out = {"_about": __doc__.strip(), "lead_time_h": LEAD_H,
       "departure_windows": {"early": "04:00", "morning": "08:00", "afternoon": "12:00"},
       "weights": {k: round(float(w[k]), 3) for k in ("early", "morning", "afternoon")},
       "departing_pax_share_by_flight_hour": {int(k): round(float(v), 3) for k, v in p.items()}}
json.dump(out, open(os.path.join(HERE, "data_derived_fmg", "gtt_window_weights.json"), "w"), indent=2)
print(out["weights"])
