# Reto V: Memento text-to-SQL over HR data

NLP Avanzado, Reto V (BBVA). A planner → executor → evaluator agent answers HR questions with SQL on DuckDB and learns between questions without retraining the LLM: a case bank stores each attempt with the evaluator's feedback, and a Q-network trained with Adam learns which past cases to show the planner.

- `memento_hr.ipynb`: the agent, the PDF's test (same question twice) and a comparison of the course's training rule with Memento's.
- `docs/index.html`: explainer page (concepts, RL step by step, simulation, plan), published as a private artifact.
- `docs/process.d2` / `process.svg`: one question through the agent, and how it learns.
- `experiments/`: the experiment register. `registry.jsonl` plus one folder per run in `runs/` (config, metrics, per-step `series.csv`, plots); `README.md` there is the generated table and `EXPERIMENTS.md` explains every run (question, method, metrics, result, lesson). Scripts: `calibrate.py` (real planner by memory condition), `jev_accuracy.py`, `bench.py` (Q-network and RL variants on simulated streams, incl. a looped transformer), `real_stream.py` (real 30-question streams: course rule, Memento, glossary in prompt, lessons notes), `passk.py` (does sampling ever pass without memory), `adapter.py` (harness adapter: GRPO + LoRA on a 0.5B model, train / validation / test splits, Mac memory and sleep guards), `hf_job.py` + `hf_pull.py` (run the adapter on a Hugging Face Jobs T4 and merge its runs back), `plots.py` (redraws every run's plots and `overview.png` from the saved data). Log a new run with `track.log_run(...)`.
- How results are tested: `EXPERIMENTS.md` → "How we test" (what the dataset is, the splits per run, accuracy and 95% intervals, the two leaks found and their clean re-tests) and "Formal results" (Lean proofs of the retrieval and GRPO lemmas).
- `docs/exp/`: D2 diagrams of the experiments' configuration: `bench.d2` (one simulated stream), `grpo.d2` (one GRPO step), `splits.d2` (what each split is used for).
- `docs/memento_sim.py`, `docs/one_step.py`, `docs/Memento.lean`, `docs/loops.d2`: the simulation, the one-step Adam demo, the Lean proofs (retrieval, GRPO) and the loop diagram behind the page.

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
uv run python experiments/bench.py test      # clean test split: fresh seeds 1000-1039 (BENCH_PROCS=3 if memory is short)
uv run python experiments/adapter.py check   # no prompt quotes another split's questions
uv run python experiments/adapter.py base    # local 0.5B model on the Mac GPU; needs >= 6 GB free memory (see E14)
uv run python experiments/plots.py           # redraw all plots from the saved runs
lean docs/Memento.lean                       # check the proofs
```

The adapter trains better on a cloud GPU (Hugging Face Jobs, T4, $0.40/h on 2026-12-18; needs `hf auth login` and credit):

```sh
uvx --from huggingface_hub hf buckets create <user>/memento-hr-runs --private
uvx --from huggingface_hub hf jobs uv run --flavor t4-small --timeout 75m -e GIT_COMMIT=$(git rev-parse --short HEAD) \
    -v ./experiments:/code -v hf://buckets/<user>/memento-hr-runs:/out experiments/hf_job.py 150 1 2 3
uvx --from huggingface_hub hf buckets sync hf://buckets/<user>/memento-hr-runs /tmp/runs && uv run python experiments/hf_pull.py /tmp/runs
```
