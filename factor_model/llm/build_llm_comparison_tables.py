"""Build the persona-level comparison tables between LLM answers and the FMG survey.

Reads  llm/outputs/answers.jsonl (LLM answers) and results/personas_fmg.json (FMG persona shares and
passenger weights, derived results only) and writes, for today's situation ("base" scenario):

  results/llm_persona_shares_base.json  no hint; choice and shares elicitation; key "<model>|<elicit>|<A/B>"
  results/llm_choice_hint_base.json     choice elicitation; no hint vs FMG hint; key "<model>|<hint>|<A/B>"

Per persona the LLM share of a mode is: choice = how often the mode was picked across the draws;
shares = mean of the reported shares across the draws. Only readable answers count, one per call
(the last readable answer if a call was repeated). Runs locally; nothing leaves the machine.
"""
import collections, json, os

HERE = os.path.dirname(os.path.abspath(__file__)); FM = os.path.dirname(HERE)
MODES = ["rail", "parked", "dropoff", "taxi", "rental", "bus_other"]


def load_answers(path=os.path.join(HERE, "outputs", "answers.jsonl")):
    keep = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("scenario") != "base" or not r.get("parsed") or "mistral" in r["model"]: continue
        keep[(r["model"], r["prompt_id"], r["elicit"], r.get("hint", "none"), r["draw"])] = r
    return list(keep.values())


def persona_shares(rows, key):
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["elicit"] == "choice": v = {m: float(r["parsed"]["mode"] == m) for m in MODES}
        else: v = {m: float(r["parsed"]["shares"].get(m, 0)) for m in MODES}
        acc[key(r)][r["persona"]].append(v)
    return {k: {p: {m: sum(x[m] for x in xs) / len(xs) for m in MODES} for p, xs in sorted(ps.items())}
            for k, ps in sorted(acc.items())}


def main():
    P = json.load(open(os.path.join(FM, "results", "personas_fmg.json"), encoding="utf-8"))["personas"]
    obs = {p["id"]: {m: p["shares"][m] for m in MODES} for p in P}
    weight = {p["id"]: p["weight"] for p in P}
    rows = load_answers()
    nohint = [r for r in rows if r.get("hint", "none") == "none"]
    t1 = persona_shares(nohint, lambda r: f'{r["model"]}|{r["elicit"]}|{r["condition"]}')
    t2 = persona_shares([r for r in rows if r["elicit"] == "choice"], lambda r: f'{r["model"]}|{r.get("hint", "none")}|{r["condition"]}')
    for name, t in (("llm_persona_shares_base.json", t1), ("llm_choice_hint_base.json", t2)):
        json.dump({"weight": weight, "obs": obs, "llm": t}, open(os.path.join(FM, "results", name), "w", encoding="utf-8"), indent=1)
        print(name, len(t), "model/condition blocks")


if __name__ == "__main__":
    main()
