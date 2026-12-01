# LLM Persona Test: Method

**Main research question.** Can LLM personas built from the FMG survey segments reproduce the access modes that Munich Airport passengers choose, and do they react plausibly when travel time or cost changes?

## 1. Inputs (Public, Sent to OpenRouter)

- **Personas:** 16 FMG segments (purpose × resident/visitor × origin zone group), from `scripts/build_personas_fmg.py`. The cards describe the passenger and contain no observed shares.
- **Options:** the 6 access modes the FMG survey uses: train (S-Bahn + regional/ÜFEX), bus, own car parked, drop-off, taxi/ride-hailing, rental/car sharing. Visitors have no own car to park.
- **Level of service (condition B):**
  - Door-to-door PT time, number of changes, trains per hour (r5r).
  - Car time (r5r, free flow).
  - MVV ticket price, airport parking fee, taxi fare (Munich tariff) and fuel. Sources: `data_public/munich_costs_2026.json`.
  - All values are population-weighted over the persona's districts.
  - Only personas fully inside the MVV area (6 of 16, a large share of passengers) get condition B, because fares outside the MVV area are not verified.

FMG data never leave the Mac. The comparison with the survey runs locally (`evaluate_llm.py`).

## 2a. Scenarios (Condition B, the 6 MVV Personas)

Every scenario says what the LLM answer is checked against. Only checked scenarios can support a claim that the LLM "predicts"; the others show whether its reactions point the right way and how large they are, which is useful for planners where no data exist.

| Scenario | What changes in the prompt | Check | Policy question |
|---|---|---|---|
| base | today's times and costs | FMG shares per persona | does the LLM reproduce today? |
| rail_delay_10 | S-Bahn about 10 min late today (signal failure) | Munich MNL (GTT): values in the private repo | everyday delays |
| rail_delay_30 | major disruption: about 30 min late, some trains cancelled | Munich MNL (GTT): values in the private repo | disruption management |
| one_change_less | a direct train, one change fewer, time saved from r5r | Munich MNL (GTT): values in the private repo | direct links (Erdinger Ringschluss 2029, ÜFEX) |
| trains_x2 | twice as many trains, half the schedule delay | Munich MNL (GTT): values in the private repo | denser timetable |
| parking_10 | parking +10 EUR per traveller (residents) | Munich MNL per persona | parking pricing |
| parking_plus20 | airport parking fees +20 % (residents) | Munich MNL: values in the private repo | price rise: how much goes to drop-off instead of rail? |
| parking_online | parking at FMG's online pre-booking price (−44 %: 7 days economy 59.99 instead of 107 EUR) | Munich MNL: values in the private repo | cheaper pre-booked parking: fewer drop-off trips but also less rail |
| dropoff_fee_5 | kerbside fee 5 EUR per car | Munich MNL: values in the private repo | pricing kiss-and-fly |
| early_flight | flight 06:30, leave home 04:00–05:00, r5r early-window times | FMG hourly shares Q1 2026: values in the private repo | first trains / night service |
| closure | no trains to MUC this week, replacement buses (+25 min, +1 change) | partial: values in the private repo | how to plan closures |
| unreliable | S-Bahn as in Oct 2025 (1 in 5 late, 1 in 11 cancelled) | direction only | value of reliability |
| arena_event | flight 21:30 on a weekday; 20,000-visitor concert at the planned MUCcc arena starts 20:00, arrivals 18:00–20:00; S8 about three quarters full (study: 78 % Leuchtenbergring–Daglfing, guideline 65 %); B 301 / A 92 exits congested (study: QSV E/F already in the 17–18 h peak), car +15 min (our assumption) | direction only | event management |
| arena_relief | same, with the study's relief concept (extra S-Bahn train pair, ÜFEX stop at Besucherpark; visitors use Besucherpark, air passengers the terminal) | direction only; rail should be higher than in arena_event | does the relief concept keep air passengers on rail? |
| oktoberfest | crowded S-Bahn in the city, city roads busier | direction only | event management |

## 2. Design

| Factor | Levels |
|---|---|
| Information | A: persona only · B: persona + times and costs |
| Scenario (B) | 11 scenarios, see 2a |
| Elicitation | choice: one passenger, one choice per call, repeated 30 times at temperature 1 · shares: "of 100 such passengers, how many use each option" |
| Models | 3–4 models from different providers via OpenRouter (choose with `--list-models`; note the exact model ids and the date in the report). Any OpenAI-compatible API works with `--api-base` and `--key-env`. |

- The option order is shuffled in every call, so position bias can be measured and averages out.
- Every call is logged with the model id, the prompt, the raw answer, tokens and cost (`outputs/answers.jsonl`).

## 3. Evaluation (`evaluate_llm.py`)

1. **Reproduction:**
   - The LLM's mode shares are compared with the FMG shares per persona.
   - The measure is the mean absolute error (pp), passenger-weighted.
   - Benchmark: the naive model, which gives every persona the overall FMG shares. The logit model's held-out error (private repo) is the second benchmark.
2. **Reaction:**
   - The rail share change for a 10 min faster train, and the parked-car share change for parking +10 EUR, are compared with the Munich MNL.
   - Two questions: is the direction right, and how large is the effect (ratio LLM / MNL)?
3. **Use of information (A vs B):**
   - Does adding times and costs make the shares more accurate?
   - Does the model react to the attributes, or does it answer from stereotypes?
4. **Answer quality:** share of unreadable answers, and position bias (how often the first option is chosen, compared with 1 / number of options).

## 4. Run Order

```bash
cd ~/Downloads/MUC_Airport_Project_Seminar_WiSe2026_TUM
python3 factor_model/llm/build_llm_inputs.py                     # prompts (public)
export OPENROUTER_API_KEY="sk-or-..."                            # Terminal only, never in a file
python3 factor_model/llm/run_llm_personas.py --list-models --match gpt
python3 factor_model/llm/run_llm_personas.py --models <id> --draws 30 --dry-run
python3 factor_model/llm/run_llm_personas.py --models <id> --draws 5 --only P01,P08      # pilot
python3 factor_model/llm/evaluate_llm.py
```

## 5. Limits to Report

- The personas are segments, not individuals, so party size, luggage, car ownership and income are unspecified.
- Car times are free flow.
- The FMG year is 2024, while the tariffs are from 2026.
- The model versions behind an OpenRouter id can change over time.
- When the GTT run is finished, condition B can use the trip parts (walking, waiting, changes, trains per hour by time of day) instead of the door-to-door time.

Source for the arena scenarios: Verkehrsuntersuchung MUCcc, submission version 20.01.2025 (Tables 2, 19–21, 47; sections 2.2, 3.2.6, 3.5.1). The study counts air passengers x1.5 for luggage, and FMG made reliable transport for air passengers a condition of the project.

## 2b Hint / No-Hint Arm (Added 1 Dec 2026)
Following the MiD hint arm of the Munich LLM-persona paper, `--hint public` adds one paragraph with overall
access shares to the prompt. Source: Munich Airport, *Annual Traffic Report 2025*, p. 11 (public): S-Bahn 34 %,
ÜFEX 2 %, private car 34 %, rental & car sharing 6 %, bus & transfer services 15 %, taxi 9 %.
`--hint fmg`: overall FMG survey shares (aggregate only, = naive benchmark); the text is read from `data_derived_fmg/llm_hint_fmg.txt`, which is only in the private repo. `--hint public` = the report figures above. `--hint none` (default) = earlier runs.
Model: Gemma (gemma-4-31b-it; gemma-3-4b-it as in the paper), shares elicitation, base situation, 5 draws.
