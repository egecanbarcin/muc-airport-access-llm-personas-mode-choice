"""
Ask LLMs, through OpenRouter, which access mode each persona chooses.

Sends ONLY the public prompts in factor_model/llm/inputs/prompts.jsonl
(persona cards without observed shares, public times and costs). No FMG data
leave the machine. Raw answers go to factor_model/llm/outputs/answers.jsonl.

Key: set it in the Terminal only, never in a file:
    export OPENROUTER_API_KEY="sk-or-..."

Usage
  python3 factor_model/llm/run_llm_personas.py --list-models [--match gpt]
  python3 factor_model/llm/run_llm_personas.py --models <id1>,<id2> --draws 30 --dry-run
  python3 factor_model/llm/run_llm_personas.py --models <id1> --draws 5 --only P01,P08     (pilot)
  python3 factor_model/llm/run_llm_personas.py --models <id1>,<id2>,<id3> --draws 30      (full run)
Options
  --elicit choice   one passenger, one choice per call (default; repeated --draws times)
  --elicit shares   "out of 100 such passengers, how many use each option" (one call per draw)
  --conditions A,B  --scenarios all (or a list, e.g. base,rail_delay_10)   --temperature 1.0
Runs are resumable: calls already in answers.jsonl are skipped.
"""
import argparse, hashlib, json, os, random, re, sys, time
import requests

LLM = os.path.dirname(os.path.abspath(__file__))
INP = os.path.join(LLM, "inputs", "prompts.jsonl")
OUT = os.path.join(LLM, "outputs", "answers.jsonl")
API = "https://openrouter.ai/api/v1"
LETTERS = "ABCDEFG"

SYSTEM = ("You simulate the real behaviour of one air passenger departing from Munich Airport (MUC). "
          "Decide as this passenger most likely would in reality, not what would be ideal or sustainable. "
          "Answer only with the JSON object that is asked for.")


# Overall-rate hint, following the MiD hint arm of the Munich LLM-persona paper. Source is PUBLIC:
# Munich Airport, Annual Traffic Report 2025, p. 11 "Structure of passenger traffic 2025 - Modal split".
# Not taken from the FMG survey files under NDA.
def _read_hint(name):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_derived_fmg", name)
    return open(p, encoding="utf-8").read() if os.path.exists(p) else None


HINTS = {"none": "",
         "public": ("Population-level reference (all air passengers travelling to Munich Airport in 2025, as published by "
                    "Munich Airport; NOT this specific passenger group): S-Bahn 34%, Airport Express train (UFEX) 2%, "
                    "private car 34%, rental car & car sharing 6%, bus & transfer services 15%, taxi 9%. "
                    "Use these overall rates as a reference and estimate whether this group differs.\n\n"),
         # FMG survey hint: overall passenger-weighted shares of the 16 personas (= naive benchmark).
         # The text is kept in data_derived_fmg/ (private), so this public code holds no FMG numbers.
         "fmg": _read_hint("llm_hint_fmg.txt")}


def user_prompt(p, order, elicit, hint="none"):
    opts = "\n".join(f"{LETTERS[i]}. {p['options'][a]}" for i, a in enumerate(order))
    sit = f"Situation: {p['situation']}\n\n" if p.get("situation") else ""
    head = (f"Passenger: {p['card']}\n\n{sit}{HINTS[hint]}The flight leaves from Munich Airport. These are the ways to get to the airport:\n{opts}\n\n")
    if elicit == "choice":
        return head + 'Which option does this passenger use? Reply as JSON: {"choice": "<letter>", "reason": "<at most 15 words>"}'
    keys = ", ".join(f'"{LETTERS[i]}": <number>' for i in range(len(order)))
    return head + ("Think of 100 passengers who fit this description. How many of them use each option? "
                   f"The numbers must add up to 100. Reply as JSON: {{{keys}}}")


def parse(text, order, elicit):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m: return None
    try: js = json.loads(m.group(0))
    except Exception: return None
    if elicit == "choice":
        c = str(js.get("choice", "")).strip().upper()[:1]
        return {"mode": order[LETTERS.index(c)]} if c and c in LETTERS[:len(order)] else None
    try:
        v = {order[LETTERS.index(k.strip().upper())]: float(x) for k, x in js.items() if k.strip().upper() in LETTERS[:len(order)]}
    except Exception: return None
    s = sum(v.values())
    return {"shares": {a: v.get(a, 0) / s for a in order}} if s > 0 else None


def call(model, messages, temperature, key, tries=8, api=None):
    api = api or API
    for k in range(tries):
        try:
            r = requests.post(f"{api}/chat/completions", timeout=120,
                              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                       "X-Title": "TUM project seminar MUC access mode"},
                              json={"model": model, "messages": messages, "temperature": temperature,
                                    "max_tokens": 1500, "reasoning": {"effort": "low"}, "usage": {"include": True}})
            if r.status_code == 200:
                js = r.json(); u = js.get("usage", {})
                return js["choices"][0]["message"].get("content", ""), u
            if r.status_code in (408, 429, 500, 502, 503, 504): time.sleep(min(60, 2 ** k) + random.random() * 2); continue
            sys.exit(f"OpenRouter error {r.status_code}: {r.text[:300]}")
        except requests.RequestException as e:
            time.sleep(min(60, 2 ** k) + random.random() * 2); last = e
    raise RuntimeError(f"no answer after {tries} tries")


def list_models(match):
    r = requests.get(f"{API}/models", timeout=60); r.raise_for_status()
    for m in sorted(r.json()["data"], key=lambda m: m["id"]):
        if match and match.lower() not in m["id"].lower(): continue
        pr = m.get("pricing", {})
        print(f"{m['id']:60s} in {float(pr.get('prompt', 0)) * 1e6:7.2f}  out {float(pr.get('completion', 0)) * 1e6:7.2f}  USD per 1M tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=""); ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--elicit", default="choice", choices=["choice", "shares"])
    ap.add_argument("--conditions", default="A,B"); ap.add_argument("--scenarios", default="all")
    ap.add_argument("--only", default=""); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--match", default="")
    ap.add_argument("--workers", type=int, default=8, help="parallel calls")
    ap.add_argument("--hint", default="none", choices=[k for k, v in HINTS.items() if v is not None], help="public = overall modal split from Munich Airport's public 2025 traffic report")
    ap.add_argument("--api-base", default=API, help="any OpenAI-compatible endpoint, e.g. https://api.openai.com/v1")
    ap.add_argument("--key-env", default="OPENROUTER_API_KEY", help="name of the environment variable that holds the key")
    a = ap.parse_args()
    if a.list_models: return list_models(a.match)
    prompts = [json.loads(l) for l in open(INP, encoding="utf-8")]
    prompts = [p for p in prompts if p["condition"] in a.conditions.split(",") and (a.scenarios == "all" or p["scenario"] in a.scenarios.split(","))
               and (not a.only or p["persona"] in a.only.split(","))]
    models = [m for m in a.models.split(",") if m]
    if not models: sys.exit("Give --models (see --list-models).")
    jobs = [(m, p, d) for m in models for p in prompts for d in range(a.draws)]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            r = json.loads(l)
            if r.get("parsed"): done.add((r["model"], r["prompt_id"], r["elicit"], r.get("hint", "none"), r["draw"]))
    todo = [j for j in jobs if (j[0], j[1]["prompt_id"], a.elicit, a.hint, j[2]) not in done]
    print(f"{len(prompts)} prompts x {a.draws} draws x {len(models)} models = {len(jobs)} calls; {len(todo)} still to do")
    if a.dry_run:
        p = prompts[0]; order = list(p["options"]); random.Random(0).shuffle(order)
        print("\n--- example prompt ---\nSYSTEM: " + SYSTEM + "\n\nUSER: " + user_prompt(p, order, a.elicit, a.hint))
        print(f"\nRough size: {len(todo)} calls x ~500 input + ~40 output tokens. Check prices with --list-models.")
        return
    key = os.environ.get(a.key_env) or sys.exit(f'Set the key first:  export {a.key_env}="..."  (Terminal only, never in a file)')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cost = 0.0; bad = 0; failed = 0
    streak, skipped = {}, set()
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def work(job):
        m, p, d = job
        if m in skipped: return None
        seed = int(hashlib.md5(f"{m}|{p['prompt_id']}|{d}".encode()).hexdigest()[:8], 16)
        order = list(p["options"]); random.Random(seed).shuffle(order)     # option order varies per draw
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(p, order, a.elicit, a.hint)}]
        try:
            text, u = call(m, msgs, a.temperature, key, api=a.api_base)
        except RuntimeError:
            return "failed"                    # nothing written: the next run picks it up again
        res = parse(text, order, a.elicit); extra = 0.0
        if res is None:                       # empty / cut-off answer: ask once more
            extra = float(u.get("cost", 0) or 0)
            text2, u2 = call(m, msgs, a.temperature, key, api=a.api_base)
            res2 = parse(text2, order, a.elicit)
            if res2: text, u, res = text2, u2, res2
        row = {"model": m, "prompt_id": p["prompt_id"], "persona": p["persona"], "condition": p["condition"],
               "scenario": p["scenario"], "elicit": a.elicit, "hint": a.hint, "draw": d, "order": order, "raw": text,
               "parsed": res, "tokens_in": u.get("prompt_tokens"), "tokens_out": u.get("completion_tokens"),
               "cost_usd": u.get("cost"), "api": a.api_base, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        return row, extra + float(u.get("cost", 0) or 0)

    with open(OUT, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            out = fu.result()
            if out is None: continue
            if out == "failed":
                failed += 1; continue
            row, c = out; m = row["model"]; cost += c
            bad += row["parsed"] is None
            streak[m] = 0 if row["parsed"] else streak.get(m, 0) + 1
            if streak[m] >= 15 and m not in skipped:
                skipped.add(m); print(f"  !! {m}: 15 unreadable answers in a row - skipping this model to save credit")
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} calls, cost so far {cost:.3f} USD, unreadable answers {bad}, no connection {failed}")
    if failed: print(f"{failed} calls got no answer (busy server). Run the same command again to fill only those.")

if __name__ == "__main__":
    main()
