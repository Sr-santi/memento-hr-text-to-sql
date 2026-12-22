"""Real-LLM streams: the same 30 questions through the notebook's agent, one fresh memory per mode.

Modes:
  notebook   course credit rule (Q on the new case), cases retrieved by Q        -> run real-stream-30
  memento    Memento credit, cosine + Q                                           -> run real-stream-30, and again in real-stream-approaches
  glossary   no memory; the planner gets the whole HR glossary in its prompt (what fine-tuning the glossary in would reach)
  notes      no retrieval; the planner gets every distinct rule the evaluator has quoted so far (a growing "lessons" note)

    uv run python experiments/real_stream.py                          # notebook memento  (Experiment 4)
    uv run python experiments/real_stream.py memento glossary notes   # Experiment 4
"""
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
MODES = sys.argv[1:] or ["notebook", "memento"]
TERM_OF = {q: t for t, qs in QUESTIONS.items() for q in qs}


def run_prompted(question, cases):
    """planner with a fixed text in place of retrieved cases, then the notebook's executor and evaluator."""
    state = {"question": question, "shown": [],
             "plan": G["chat"]("planner", G["PLANNER"].format(schema=G["SCHEMA"], cases=cases), question)}
    state |= G["executor"](state)
    return state | G["evaluator"](state)


rows = []
for mode in MODES:
    G["memory"], lessons = G["Memory"]("memento" if mode in ("glossary", "notes") else mode), {}
    for step, q in enumerate(stream, 1):
        if mode == "glossary":
            out = run_prompted(q, "HR glossary (exact definitions):\n" + "\n".join(f"- {t} = {r}" for t, r in G["GLOSSARY"].items()))
        elif mode == "notes":
            out = run_prompted(q, "Lessons from the evaluator so far:\n" + "\n".join(f"- {l}" for l in lessons.values())
                               if lessons else "No past cases.")
            if out["term"]:
                lessons[out["term"]] = out["feedback"].split(". ", 1)[1]  # "HR glossary: term = rule"
        else:
            out = G["agent"].invoke({"question": q})
        got = None if out["result"] is None else G["answer_count"](out["result"])
        shown = [G["memory"].cases[i] for i in out["shown"]] if mode in ("notebook", "memento") else []
        rows.append({"mode": mode, "step": step, "question": q, "term": out["term"], "answer": got, "reward": out["reward"],
                     "shown_terms": "|".join(TERM_OF.get(c["question"], "?") for c in shown),
                     "shown_rewards": "|".join(f"{c['reward']:.0f}" for c in shown), "sql": out["sql"]})
        print(mode, step, out["term"], got, out["reward"], rows[-1]["shown_terms"], flush=True)
df = pd.DataFrame(rows)
summary = df.groupby("mode").reward.agg(["mean", "sum"])
print(summary)
ledger = pd.DataFrame(G["LEDGER"])
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3))
for mode, color in zip(MODES, ["#c8341a", "#18794a", "#1d7fa3", "#d6127e"] if MODES[0] == "notebook" else ["#18794a", "#1d7fa3", "#d6127e"]):
    g = df[df["mode"] == mode]
    ax.plot(g.step, g.reward.cumsum(), color=color, label=f"{mode}: {int(g.reward.sum())}/{N}")
ax.plot(range(1, N + 1), range(1, N + 1), ":", color="#999", label="all right")
ax.set_xlabel("question #"); ax.set_ylabel("cumulative correct"); ax.legend(); ax.set_title("Real LLM stream, same 30 questions")
UPDATES = MODES == ["notebook", "memento"]
log_run("real-stream-30" if UPDATES else "real-stream-approaches", "real",
        "Does the real agent match the bench? Same 30-question stream, notebook vs memento credit" if UPDATES else
        f"Same 30-question stream: {', '.join(MODES)}. Which way of carrying the glossary works best?",
        {"N": N, "seed": SEED, "modes": MODES, "chat_model": G["CHAT_MODEL"], "evaluator": "Jev + glossary SQL (exact)", "K": 2, "lr": 0.01},
        {f"success {m}": round(r["mean"], 3) for m, r in summary.iterrows()}
        | {"calls": len(ledger), "usd": round(ledger["usd"].sum(), 5), "seconds": round(ledger["seconds"].sum(), 1)},
        "Bench prediction at e = 0: memento ≈ 0.90 (3 first-time terms fail), notebook ≈ 0.33." if UPDATES else
        "glossary = the ceiling a model that knew the glossary (prompted or fine-tuned) could reach on this stream.",
        series=df, plots={"cumulative.png": fig})
