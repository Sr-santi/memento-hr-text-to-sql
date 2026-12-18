# Reto V: Memento text-to-SQL over HR data

NLP Avanzado, Reto V (BBVA). A planner → executor → evaluator agent answers HR questions with SQL on DuckDB and learns between questions without retraining the LLM: a case bank stores each attempt with the evaluator's feedback, and a Q-network trained with Adam learns which past cases to show the planner.

- `memento_hr.ipynb`: the agent, the PDF's test (same question twice) and a comparison of the course's training rule with Memento's.
- `docs/index.html`: explainer page (concepts, RL step by step, simulation, plan), published as a private artifact.
- `docs/process.d2` / `process.svg`: one question through the agent, and how it learns.
- `experiments/`: the experiment register. `registry.jsonl` plus one folder per run in `runs/` (config, metrics, per-step `series.csv`, plots); `README.md` there is the generated table and `EXPERIMENTS.md` explains every run (question, method, metrics, result, lesson). Scripts: `calibrate.py` (real planner by memory condition), `jev_accuracy.py`, `bench.py` (Q-network and RL variants on simulated streams, incl. a looped transformer), `real_stream.py` (real 30-question streams: course rule, Memento, glossary in prompt, lessons notes), `passk.py` (does sampling ever pass without memory), `adapter.py` (harness adapter: GRPO + LoRA on a 0.5B local model, with memory and sleep guards). Log a new run with `track.log_run(...)`.
- `docs/memento_sim.py`, `docs/one_step.py`, `docs/Memento.lean`, `docs/loops.d2`: the simulation, the one-step Adam demo, the Lean proof and the loop diagram behind the page.

## Run

```sh
cp .env.example .env   # put your OpenRouter key in OPENROUTER_API_KEY
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace memento_hr.ipynb
```

The notebook downloads the HR CSV into `data/` (git-ignored) on first run. One full run makes about 44 model calls and cost US$0.005 on 2026-12-15.

Experiments (from `challenge_5/`):

```sh
uv run python experiments/calibrate.py       # real LLM, ~$0.02
uv run python experiments/jev_accuracy.py    # real LLM, <$0.001
uv run python experiments/bench.py check     # self-check, then: sweep | main | case_text (simulated, 1-4 min each)
uv run python experiments/real_stream.py     # real LLM, ~$0.02, ~4 min (add: memento glossary notes)
uv run python experiments/passk.py           # real LLM, ~$0.03
uv run python experiments/adapter.py base    # local 0.5B model on the Mac GPU; needs >= 6 GB free memory (see E14)
```
