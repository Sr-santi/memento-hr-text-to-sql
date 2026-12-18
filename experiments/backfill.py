"""One-time, already applied (legacy outputs now live in runs/): registers the runs made before the register existed (2026-12-14/15). Outputs re-run on 2026-12-17 where cheap."""
from pathlib import Path
from track import log_run

LEGACY = Path("/private/tmp/claude-503/s/371115410402/scratchpad/legacy")

log_run("toy-sim-policies", "sim", "Which retrieval rule lets run 2 succeed? (synthetic 64-d embeddings, guessed planner)",
        {"script": "docs/memento_sim.py", "seeds": 200, "K": 2, "dim": 64, "p_follow": 0.95, "p_guess": 0.10,
         "policies": {"A": "cosine", "B": "notebook Q (trains on new case)", "C": "Memento Q (trains on shown cases)",
                      "D": "cosine + Memento Q"}, "optimizer": "Adam lr 0.01, 1 step/episode"},
        {"pdf_run2_all": 0.92, "warm_run2_A": 0.95, "warm_run2_B": 0.24, "warm_run2_C": 0.47, "warm_run2_D": 0.95,
         "stream40_late_all": 0.95, "late_err0": 0.95, "late_err10": 0.87, "late_err20": 0.81, "late_err30": 0.74},
        "First run 2026-12-14; same numbers on re-run 2026-12-17. Planner probabilities were guesses (measured later in planner-calibration).",
        files={"output.txt": (LEGACY / "sim.txt").read_text()}, when="2026-12-14 17:00")

log_run("one-adam-step", "unit", "How far does one Adam step move the notebook's Q-network?",
        {"script": "docs/one_step.py", "params": 1573889, "embed_dim": 1536, "lr": 0.01},
        {"Q_after_r0": 0.083, "Q_after_r1": 0.259, "Q_after_r1_again": 0.495, "unrelated_pair_moves": "0.496→0.479→0.485→0.490"},
        "First Adam step moves every weight by lr·sign(g): Q of the trained pair jumps, unrelated pairs barely move.",
        files={"output.txt": (LEGACY / "one_step.txt").read_text()}, when="2026-12-14 17:16")

log_run("notebook-pdf-and-warm-bank", "real", "PDF test (same question twice) and warm bank, notebook vs memento credit",
        {"notebook": "memento_hr.ipynb", "chat_model": "google/gemini-3.1-flash-lite", "evaluator": "~typesafe/jev-latest + glossary SQL",
         "embedder": "paraphrase-multilingual-MiniLM-L12-v2", "K": 2, "lr": 0.01, "seed": 28, "temperature": 0},
        {"pdf_run1_answer": 144, "pdf_run2_answer": 30, "warm_step6_notebook": 67, "warm_step6_memento": 30,
         "calls": 44, "usd": 0.0048},
        "Memory alone fixes the PDF test. With a warm bank, notebook credit ranked the Rising Star case 4th (Q 0.428, cosine 0.768).",
        when="2026-12-15 19:21")
