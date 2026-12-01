#!/bin/bash
# LLM persona test: pilot + main run + evaluation, in one go.
# Usage (Terminal):  bash ~/Downloads/MUC_Airport_Project_Seminar_WiSe2026_TUM/factor_model/llm/run_all.sh
# The API key is asked for once, hidden while you paste it, kept in memory only
# for this run, and never written to any file.
set -e
cd "$(dirname "$0")/../.."          # project folder
MODELS="openai/gpt-6-luna,deepseek/deepseek-v4.1-flash-1017,google/gemini-4-hydrogen"   # Mistral dropped: empty answers (30 Nov)
PILOT="openai/gpt-6-luna"

python3 -c "import requests, pandas, numpy" 2>/dev/null || pip3 install --user requests pandas numpy

if [ -z "$OPENROUTER_API_KEY" ]; then
  read -r -s -p "Paste your OpenRouter key (it stays hidden) and press Enter: " OPENROUTER_API_KEY; echo
fi
export OPENROUTER_API_KEY

echo "== 1. Check model names and prices"
python3 - "$MODELS" <<'PY'
import sys, requests
ids = {m["id"]: m.get("pricing", {}) for m in requests.get("https://openrouter.ai/api/v1/models", timeout=60).json()["data"]}
bad = []
for m in sys.argv[1].split(","):
    p = ids.get(m)
    if p: print(f"  {m:45s} OK   in {float(p['prompt'])*1e6:6.2f}  out {float(p['completion'])*1e6:6.2f} USD per 1M tokens")
    else: bad.append(m); print(f"  {m:45s} NOT FOUND - similar: " + ", ".join([i for i in ids if i.split('/')[0] == m.split('/')[0]][:6]))
if bad: sys.exit("Edit MODELS at the top of run_all.sh with the names shown, then run again.")
PY

echo "== 2. Build prompts"
python3 factor_model/llm/build_llm_inputs.py

echo "== 3. Pilot: $PILOT, 3 draws (skipped automatically if already done)"
caffeinate -i python3 factor_model/llm/run_llm_personas.py --models "$PILOT" --draws 3
python3 factor_model/llm/evaluate_llm.py > /dev/null
python3 - <<'PY'
import json
q = json.load(open("factor_model/results/llm_eval.json"))["answer_quality"]
for k, v in q.items():
    print(" ", k, v)
    if v["unreadable_share"] > 0.2: raise SystemExit("Too many unreadable answers in the pilot - stopping. Send the output to Claude.")
PY

echo "== 4. Main run: 4 models, 10 draws (about 2 USD, 1-3 hours; finished calls are skipped if you restart)"
caffeinate -i python3 factor_model/llm/run_llm_personas.py --models "$MODELS" --draws 10

echo "== 4b. Second way of asking: 'of 100 such passengers, how many use each option' (4 models, 5 draws)"
caffeinate -i python3 factor_model/llm/run_llm_personas.py --models "$MODELS" --draws 5 --elicit shares

echo "== 5. Evaluation"
python3 factor_model/llm/evaluate_llm.py
unset OPENROUTER_API_KEY
echo "Done. Tell Claude 'LLM run finished'."
