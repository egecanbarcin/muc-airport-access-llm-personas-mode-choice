"""
LLM factor test (Stage B): ask language models for airport-access mode shares
of district-level passenger groups, using ONLY public information.

Each card = one Bavarian district x purpose (business/private) x traveller
type (resident/visitor). The card tells the model what the logit also knows:
distance to MUC, settlement density, everyday PT share (MiD 2023) and, once
r5r has run, door-to-door car and public transport times. No FMG numbers,
counts or shares are ever sent. Four "no-district" control cards (segment only)
show what the district information adds.

Every request and answer is archived in results/llm_runs/<run>/responses.jsonl.
The run can be stopped and restarted: finished calls are skipped.

Setup (once):
    pip3 install requests pandas numpy
    export OPENROUTER_API_KEY=...          # never write the key into a file
Usage (from the project folder):
    python3 factor_model/llm_factor_test.py --dry-run           # shows cards, call count; no API calls
    python3 factor_model/llm_factor_test.py --run pilot --reps 2 --models openai/gpt-4.1-mini
    python3 factor_model/llm_factor_test.py --run main --reps 5
Then: python3 factor_model/compare_llm_vs_logit.py --run main
"""
import argparse, json, os, re, threading, time, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PUBLIC_FILE = os.path.join(HERE, "data_public", "zones_public.csv")
TT_FILE = os.path.join(HERE, "data_public", "district_travel_times.csv")
RUNS = os.path.join(HERE, "results", "llm_runs")
API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODELS = ["openai/gpt-4.1", "openai/gpt-4.1-mini", "qwen/qwen3-235b-a22b", "google/gemma-3-4b-it"]
ALTS = ["rail", "parked", "dropoff", "taxi", "rental", "bus_other"]

SYSTEM = "You are a transport research assistant. You estimate how groups of air passengers reach the airport."
TASK = """Population: passengers who start their air journey at Munich Airport (MUC), Germany; transfer passengers are excluded.

Group: {card}

Question: Out of 100 passengers in this group, what share reaches the airport by each of these categories?
- rail: S-Bahn or regional train
- parked: own car, parked at the airport or at an off-airport car park (including a shuttle from that car park)
- dropoff: dropped off by car (family, friends or colleagues)
- taxi: taxi or ride-hailing
- rental: rental car or car sharing
- bus_other: bus, coach, hotel shuttle or any other means
{parked_note}
Answer only with one JSON object with exactly these keys and probabilities between 0 and 1 that sum to 1:
{{"rail": ..., "parked": ..., "dropoff": ..., "taxi": ..., "rental": ..., "bus_other": ...}}"""
VISITOR_NOTE = "These travellers are visitors without their own car at the airport, so parked must be 0.\n"

# ---------------------------------------------------------------- cards
def place_name(n):
    if n.endswith(", Kreisfreie Stadt"):
        return "the city of " + n.replace(", Kreisfreie Stadt", "")
    return "the district (Landkreis) of " + n.replace(", Landkreis", "")

def build_cards():
    z = pd.read_csv(PUBLIC_FILE)
    z = z[z.nuts.str.match(r"DE2")].copy()           # Bavaria (same area as the r5r network)
    have_tt = os.path.exists(TT_FILE)
    if have_tt:
        z = z.merge(pd.read_csv(TT_FILE), on="nuts", how="left")
    cards = []
    for _, r in z.iterrows():
        facts = [f"{place_name(r.nuts_name_gisco)[0].upper() + place_name(r.nuts_name_gisco)[1:]} lies about "
                 f"{r.dist_pw_km:.0f} km (straight line) from the airport.",
                 f"Settled areas there have about {r.density_settled:,.0f} inhabitants per km².",
                 f"In everyday life, about {r.mid_pt_share_trips:.0f}% of trips by residents of this area are made by public transport."]
        if have_tt and pd.notna(r.get("tt_pt")) and pd.notna(r.get("tt_car")):
            facts.append(f"Door to door, the trip to the airport takes about {r.tt_car:.0f} minutes by car and about "
                         f"{r.tt_pt:.0f} minutes by public transport.")
        for business in (1, 0):
            for visitor in (0, 1):
                who = "business" if business else "private (leisure or visiting friends and family)"
                if visitor:
                    head = f"Travellers on a {who} trip who have been staying in {place_name(r.nuts_name_gisco)} and now fly home."
                else:
                    head = f"Travellers on a {who} trip who live in {place_name(r.nuts_name_gisco)} and start their trip from home."
                facts_v = facts
                cards.append(dict(card_id=f"{r.nuts}_{'B' if business else 'P'}_{'V' if visitor else 'R'}",
                                  condition="district", nuts=r.nuts, business=business, visitor=visitor,
                                  text=head + " " + " ".join(facts_v)))
    for business in (1, 0):                              # no-district controls
        for visitor in (0, 1):
            who = "business" if business else "private (leisure or visiting friends and family)"
            head = (f"Travellers on a {who} trip who have been visiting Bavaria and now fly home." if visitor else
                    f"Travellers on a {who} trip who live in Bavaria and start their trip from home.")
            cards.append(dict(card_id=f"CONTROL_{'B' if business else 'P'}_{'V' if visitor else 'R'}",
                              condition="control", nuts="", business=business, visitor=visitor, text=head))
    return pd.DataFrame(cards), have_tt

def prompt(card):
    return TASK.format(card=card.text, parked_note=VISITOR_NOTE if card.visitor else "")

# ---------------------------------------------------------------- API
def parse(text, visitor):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m: return None, "no JSON"
    try: obj = json.loads(m.group(0))
    except Exception: return None, "bad JSON"
    if set(obj) != set(ALTS): return None, f"keys {sorted(obj)}"
    try: p = np.array([float(obj[a]) for a in ALTS])
    except Exception: return None, "non-numeric"
    if (p < 0).any() or (p > 1).any(): return None, "out of [0,1]"
    if visitor and p[ALTS.index("parked")] > 0.02: return None, "parked > 0 for visitor"
    if not 0.97 <= p.sum() <= 1.03: return None, f"sum {p.sum():.3f}"
    if visitor: p[ALTS.index("parked")] = 0.0
    return dict(zip(ALTS, (p / p.sum()).round(6).tolist())), None

def call(model, card, seed, args):
    import requests
    body = {"model": model, "temperature": args.temperature, "seed": seed, "max_tokens": 400,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(card)}]}
    if args.json_mode: body["response_format"] = {"type": "json_object"}
    if args.no_fallback: body["provider"] = {"allow_fallbacks": False}
    t0 = time.time()
    r = requests.post(API_URL, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                      json=body, timeout=120)
    out = {"model": model, "card_id": card.card_id, "seed": seed, "request": body, "http": r.status_code,
           "seconds": round(time.time() - t0, 2), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        j = r.json(); out["response"] = j
        text = j["choices"][0]["message"]["content"]; out["usage"] = j.get("usage")
    except Exception as e:
        out.update(status="request_failed", error=str(e)[:300]); return out
    probs, err = parse(text, card.visitor)
    out.update(status="ok" if probs else "invalid", probs=probs, error=err)
    return out

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot"); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--json-mode", action="store_true", help="ask the API for JSON output (not all models support it)")
    ap.add_argument("--no-fallback", action="store_true", help="forbid OpenRouter provider fallback")
    ap.add_argument("--limit-cards", type=int, default=0, help="only the first N district cards (for a pilot)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cards, have_tt = build_cards()
    if args.limit_cards:
        cards = pd.concat([cards[cards.condition == "district"].head(args.limit_cards), cards[cards.condition == "control"]])
    n_calls = len(cards) * args.reps * len(args.models)
    print(f"{len(cards)} cards ({(cards.condition == 'district').sum()} district + {(cards.condition == 'control').sum()} control), "
          f"{args.reps} repeats, {len(args.models)} models -> {n_calls} calls. Travel times in cards: {have_tt}")
    if args.dry_run:
        for i in [0, 1, len(cards) - 1]:
            print("\n----- example prompt:", cards.iloc[i].card_id, "\n" + prompt(cards.iloc[i]))
        return
    if "OPENROUTER_API_KEY" not in os.environ:
        raise SystemExit("Set OPENROUTER_API_KEY in your terminal first (export OPENROUTER_API_KEY=...).")

    run_dir = os.path.join(RUNS, args.run); os.makedirs(run_dir, exist_ok=True)
    cards.to_csv(os.path.join(run_dir, "cards.csv"), index=False)
    with open(os.path.join(run_dir, "settings.json"), "w") as fh:
        json.dump({**vars(args), "have_travel_times": have_tt, "system": SYSTEM, "task_template": TASK,
                   "cards_sha256": hashlib.sha256(cards.to_csv(index=False).encode()).hexdigest()}, fh, indent=1)
    log = os.path.join(run_dir, "responses.jsonl"); done = set()
    if os.path.exists(log):
        for line in open(log):
            o = json.loads(line)
            if o.get("status") == "ok": done.add((o["model"], o["card_id"], o["rep"]))
    lock = threading.Lock()
    jobs = [(m, c, rep) for m in args.models for _, c in cards.iterrows() for rep in range(args.reps)
            if (m, c.card_id, rep) not in done]
    print(f"{len(jobs)} calls to do ({len(done)} already done).")

    def work(job):
        m, c, rep = job
        for attempt in range(args.max_attempts):
            seed = 1000 * rep + 100000 * attempt + 7
            o = call(m, c, seed, args); o.update(rep=rep, attempt=attempt)
            with lock:
                with open(log, "a") as fh: fh.write(json.dumps(o, ensure_ascii=False) + "\n")
            if o["status"] == "ok": return "ok"
            if o["status"] == "request_failed": time.sleep(5)
        return o["status"]

    stats = {}
    with ThreadPoolExecutor(args.workers) as ex:
        for i, s in enumerate(ex.map(work, jobs), 1):
            stats[s] = stats.get(s, 0) + 1
            if i % 50 == 0 or i == len(jobs): print(f"  {i}/{len(jobs)} {stats}", flush=True)

    # mean prediction per model x card (valid answers only)
    rows = [json.loads(l) for l in open(log)]
    ok = pd.DataFrame([{**{"model": o["model"], "card_id": o["card_id"], "rep": o["rep"]}, **o["probs"]}
                       for o in rows if o.get("status") == "ok"]).drop_duplicates(["model", "card_id", "rep"])
    mean = ok.groupby(["model", "card_id"])[ALTS].mean().join(ok.groupby(["model", "card_id"]).size().rename("n_valid"))
    mean = mean.reset_index().merge(cards[["card_id", "condition", "nuts", "business", "visitor"]], on="card_id")
    mean.to_csv(os.path.join(run_dir, "llm_mean_predictions.csv"), index=False)
    status = pd.Series([o.get("status") for o in rows]).value_counts().to_dict()
    print("Archive status counts:", status, "\nSaved", os.path.join(run_dir, "llm_mean_predictions.csv"))

if __name__ == "__main__":
    main()
