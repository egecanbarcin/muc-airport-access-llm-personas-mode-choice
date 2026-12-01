# Factor Model: What Drives MUC Access Mode Choice (Stage A)

Everything in this folder runs on your own machine. FMG data never leave it;
only derived results (coefficients, factor importance, effects, fit) are
written to `results/`.

## Files

| File | What it is |
|---|---|
| `data_public/zones_public.csv` | Public variables per NUTS-3 district: Zensus 2022 population, population-weighted distance to MUC, settlement density, population-weighted centre; MiD 2023 district estimates (everyday PT and car trip shares, daily km). |
| `data_public/origins_1km_BY_BW.csv` | 55,671 population-weighted 1 km origin points (Zensus 2022) for r5r. |
| `estimate_factor_model.py` | Aggregate multinomial logit on the FMG zone data (district x purpose x resident/visitor). Writes `results/factor_model_v0.json` and `.md`. |
| `llm_factor_test.py` | Stage B: district cards from public data only, sent to LLMs through OpenRouter; every request/answer archived in `results/llm_runs/<run>/`. Resumable; `--dry-run` shows the cards without calling anything. |
| `compare_llm_vs_logit.py` | Compares a run with the FMG data and the logit: share errors against benchmarks and the noise floor, and the factor effects (sign, size ratio, ranking) from the same logit fitted to the LLM answers. |
| `estimate_munich_mnl.py` | Munich MNL for the MVV area 2026 (city + 17 districts) with generic cost (and, after r5r, time) coefficients; value of time, what-if effects, leave-one-district-out error. Writes `results/munich_mnl.*`. |
| `data_public/munich_costs_2026.json` | Public 2026 tariffs with sources: MVV fares by zones, Munich taxi tariff, MUC parking, fuel price, occupancy. Edit here. |
| `data_public/mvv_district_zones.csv` | MVV fare zone per district (ESTIMATES, column verified = no). Check each in the MVV ZonenCheck and correct. |
| `r5r_district_travel_times.R` | r5r script: PT and car travel time to MUC per district. Writes `data_public/district_travel_times.csv`, which the model then uses automatically. |

## Run

```
python3 factor_model/estimate_factor_model.py
```
Needs Python with pandas, numpy, scipy, openpyxl. Reads
`source_material/FMG_MUC_FILTERDATA_Access_ModalSplit_Overview_final.xlsx` (sheet 3).

## Model (Version 0)

- Alternatives: rail (S-Bahn + ÜFEX, reference), car parked (all parking types),
  dropped off, taxi/ride-hailing, rental/car sharing, bus/other.
  Parking is unavailable to visitors.
- Each non-rail alternative has a constant plus: business, visitor, log distance,
  log settlement density, everyday PT share (MiD), and later the PT/car time ratio.
- Mode counts are expanded passengers / 650 (rough interviews), so standard
  errors are indicative only.
- Factor importance = loss of log-likelihood when a factor is removed. Correlated
  factors (density and PT habit, r = 0.72) share explanatory power, so their
  individual shares understate their joint effect.
- Validation: 5-fold cross-validation by district, compared with a model that only
  knows purpose and resident/visitor.

## Stage B: LLM Test

```
export OPENROUTER_API_KEY=...                               # in the terminal, never in a file
python3 factor_model/llm_factor_test.py --dry-run           # 388 cards; check the prompts
python3 factor_model/llm_factor_test.py --run pilot --reps 2 --limit-cards 20 --models openai/gpt-4.1-mini
python3 factor_model/llm_factor_test.py --run main --reps 5 # all cards, 4 models
python3 factor_model/compare_llm_vs_logit.py --run main
```
Cards contain only public facts (distance, density, MiD everyday PT share and, once r5r has run,
door-to-door car and PT times). Run the main test after the travel times exist, so cards and
logit use the same information. `results/llm_runs/_selftest/` holds invented answers used only
to test the pipeline; ignore it.

## Next Steps

1. Download the Bavaria OSM file and a GTFS feed (links in the R script), run the R
   script, then rerun the Python model: the travel-time ratio enters automatically.
2. Add car ownership (KBA / Regionalatlas) and income (INKAR) as columns in
   `zones_public.csv` and list them in `zone_vars` in `load()`.
3. Stage B: use the same factors (public values only) in LLM persona cards and
   compare the LLM's implied effects with `results/factor_model_v0.json`.
