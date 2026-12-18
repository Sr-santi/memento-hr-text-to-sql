"""Real-LLM check of the simulator: one stream of 30 questions through the notebook's agent, notebook vs memento mode.
The bench predicts (e = 0): memento ~ only the first question of each term fails; notebook ~ 0.3 success.
Run from challenge_5/: uv run python experiments/real_stream.py   (~60 questions, ~$0.02)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from calibrate import G  # runs the notebook's setup cells
from questions import QUESTIONS
from track import log_run

N, SEED = 30, 0
rng = np.random.default_rng(SEED)
terms = list(QUESTIONS)
stream = [QUESTIONS[terms[rng.integers(3)]][rng.integers(10)] for _ in range(N)]
rows = []
for mode in ("notebook", "memento"):
    G["memory"] = G["Memory"](mode)
    for step, q in enumerate(stream, 1):
        out = G["agent"].invoke({"question": q})
        got = None if out["result"] is None else G["answer_count"](out["result"])
        rows.append({"mode": mode, "step": step, "question": q, "term": out["term"], "answer": got, "reward": out["reward"]})
        print(mode, step, out["term"], got, out["reward"], flush=True)
df = pd.DataFrame(rows)
first = df.groupby("mode").apply(lambda g: g.drop_duplicates("term").index.size)
summary = df.groupby("mode").reward.agg(["mean", "sum"])
print(summary)
ledger = pd.DataFrame(G["LEDGER"])
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3))
for mode, color in (("notebook", "#c8341a"), ("memento", "#18794a")):
    g = df[df["mode"] == mode]
    ax.plot(g.step, g.reward.cumsum(), color=color, label=f"{mode}: {int(g.reward.sum())}/{N}")
ax.plot(range(1, N + 1), range(1, N + 1), ":", color="#999", label="all right")
ax.set_xlabel("question #"); ax.set_ylabel("cumulative correct"); ax.legend(); ax.set_title("Real LLM stream, same 30 questions")
log_run("real-stream-30", "real", "Does the real agent match the bench? Same 30-question stream, notebook vs memento credit",
        {"N": N, "seed": SEED, "chat_model": G["CHAT_MODEL"], "evaluator": "Jev + glossary SQL (exact)", "K": 2, "lr": 0.01},
        {f"success {m}": round(r["mean"], 3) for m, r in summary.iterrows()}
        | {"calls": len(ledger), "usd": round(ledger["usd"].sum(), 5), "seconds": round(ledger["seconds"].sum(), 1)},
        "Bench prediction at e = 0: memento ≈ 0.90 (3 first-time terms fail), notebook ≈ 0.33.",
        series=df, plots={"cumulative.png": fig})
