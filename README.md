# Access Mode Choice to Munich Airport (MUC): Factors, Generalised Travel Time and LLM Personas

**TUM MSc Project Seminar "Mobility Hub Munich International Airport" (WS 2026/27), Topic 3**
Ege Can Barçın and Rodrigo Iturralde · Supervisor: Ioannis Tzachristas

This repository holds the **code, public input data and method documentation** of our study of how air passengers reach Munich Airport. The analysis also uses the Flughafen München GmbH (FMG) passenger survey and flight plans, which are confidential. Neither those files nor any results derived from them are included here. Scripts that need them are marked below, and they run only where the data are available. See [`DATA_RULES.md`](DATA_RULES.md).

## Research Question

**Main:** can LLM personas built from passenger survey segments reproduce how MUC passengers choose their access mode, and react plausibly when travel time or cost changes?

| | Sub-question | Code |
|---|---|---|
| RQ1 | Which factors drive access mode choice, and how strongly (effect sizes, BIC, held-out error; no p-values)? | `factor_model/estimate_factor_model.py`, `scripts/test_factor_combinations.py`, `scripts/build_personas_fmg.py` |
| RQ2 | How competitive is public transport against the car by location, purpose and time of day (generalised travel time, GTT)? | `r5r_*.R`, `scripts/gtt_model.py`, `scripts/airside_window_weights.py` |
| RQ3 | How do passengers trade money against time (tickets, parking, taxi, drop-off)? | `estimate_munich_mnl.py`, `scripts/munich_mnl_*.py` |
| RQ4 | Do LLM personas match the observed shares and the logit model's reactions? | `factor_model/llm/` |
| RQ5 | Which measures, disruptions and events shift passengers to or from rail? | `scripts/gtt_mnl_scenarios.py`, scenarios in `llm/METHOD.md` |

## Methods in Short

- **Personas:** survey segments (trip purpose, resident or visitor, origin zone) are merged until neighbouring groups differ meaningfully (Cramér's V). The result is 16 personas, described in plain words only: [`factor_model/llm/inputs/personas_public.csv`](factor_model/llm/inputs/personas_public.csv).
- **Generalised travel time:** r5r (OpenStreetMap + GTFS Germany) on 1 km Zensus origins, in three departure windows (04:00, 08:00, 12:00).
  `GTT = 2·walk + ride + 2·transfer wait + 10 min·changes + schedule delay`, where schedule delay `SD = Σh² / 2Σh` over the arrival gaps at MUC. Weights and sources are in `data_public/gtt_parameters.json`.
- **Choice models:** an aggregate multinomial logit for Bavaria (zone × purpose × resident/visitor) and a Munich MNL for the MVV area (cost + time / GTT, value of time, what-if scenarios). Models are compared by effect size, log-likelihood gain, BIC and held-out error rather than p-values.
- **LLM persona test (OpenRouter):** persona cards sent to several models (gpt-6-luna, DeepSeek V4.1 Flash, Gemma 3 27B, Gemma 4 31B).
  - Conditions: A = card only; B = card plus door-to-door time, changes, frequency and price per option.
  - Elicitation: one choice per call, or shares out of 100 passengers.
  - Hint arms: no hint, overall survey shares, or public airport modal split.
  - 14 scenarios besides today's situation: S-Bahn delays, closures, fewer changes, more trains, parking prices, a drop-off fee, early flights, and events at the planned MUCcc arena and Oktoberfest.
  - Answers are scored against the survey with mean absolute error vs a naive benchmark, bias per mode, rank correlation and group contrasts. Reactions are compared with the MNL.

## Repository Layout

```
factor_model/
  estimate_factor_model.py        aggregate MNL on survey zone data            [needs FMG data]
  estimate_munich_mnl.py          Munich MNL (MVV area), value of time          [needs derived FMG results]
  llm_factor_test.py, compare_llm_vs_logit.py   Stage B pilot (district cards from public data)
  r5r_district_travel_times.R     r5r: PT and car travel time to MUC per district
  r5r_gtt_components.R            r5r: trip parts per origin in 3 departure windows
  scripts/                        GTT model, personas, scenarios, public input builders
  data_public/                    public inputs: Zensus/MiD zones, tariffs, punctuality, MUCcc arena study, r5r outputs
  llm/                            prompt builder, runner (OpenRouter), evaluation, figure scripts, prompts
```

## How to Run

Python 3.11+ (`pip install -r requirements.txt`) and R with `r5r` + `dplyr` (Java 21, at least 10 GB heap).

```bash
# 1. travel times (public): put the Bavaria .osm.pbf (Geofabrik) and GTFS feeds (gtfs.de) in factor_model/data_public/r5r/
Rscript factor_model/r5r_district_travel_times.R
Rscript factor_model/r5r_gtt_components.R              # outputs already in data_public/r5r_steps/

# 2. LLM persona test: prompts are public, the API key is asked for and kept out of files
python3 factor_model/llm/build_llm_inputs.py
python3 factor_model/llm/run_llm_personas.py --dry-run --models openai/gpt-6-luna   # shows a prompt, no call
export OPENROUTER_API_KEY=...                          # in the terminal only
python3 factor_model/llm/run_llm_personas.py --models openai/gpt-6-luna --draws 5 --elicit shares --scenarios base --workers 8
```

Scoring the answers (`evaluate_llm.py`, `build_llm_comparison_tables.py`) and the persona, factor and GTT models need the survey-derived tables. Those exist only on the team's machine and in the private repository.

## Related Work

- LLM persona data model study on MiD 2023 and Munich Airport (supervisor): [jtzach/air-passenger-LLM-PDM-study](https://github.com/jtzach/air-passenger-LLM-PDM-study)

## Data Sources (Public)

OpenStreetMap (Geofabrik), GTFS Germany (gtfs.de), Zensus 2022, MiD 2023 (published district estimates and tables), MVV tariffs 2026, Munich taxi tariff, MUC parking prices, Bavarian Landtag Drs. 19/11421 (S-Bahn punctuality), DB/BEG punctuality reports, Verkehrsuntersuchung MUCcc (20.01.2025), Munich Airport Annual Traffic Report 2025.
