# Data Rules

1. **FMG source data never enter a repository**, private or public: no survey workbooks, no flight plans
   (`source_material/`, `Airside/`), no single survey rows, no screenshots of them. `.gitignore` blocks the usual
   paths and file types; check `git status` before every commit anyway.
2. **FMG source data are processed only on Ege's Mac** (local Python/R). Only derived results leave it:
   persona shares and weights, model coefficients, aggregate shares, figures.
3. **Derived FMG results** (folders `data_derived_fmg/`, `results/`, `llm/outputs/`, `poster_figures/`, `docs/`)
   belong only in the **private** repository. The public repository holds code, public data and documentation.
4. **LLM prompts** contain only persona descriptions, public travel times and public prices. The single exception
   is the `--hint fmg` arm, which adds six overall FMG mode shares (an aggregate, agreed by the team on 1 Dec 2026).
5. **API keys** are typed into the hidden prompt of `run_all.sh` or `export`ed in the terminal. They never go into
   a file, a commit, a chat or an issue. If a key is ever exposed, delete it on openrouter.ai and create a new one.
6. **Big public files** (OSM extract, GTFS feeds, r5r network, about 5 GB) are not committed. The README says
   where to download them.
