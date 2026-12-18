"""Would RL on the planner LLM itself (a harness adapter) get any learning signal at cold start?
GRPO learns only from groups where some samples pass and some fail. Here: the real planner + executor, no memory,
temperature 1, k = 8 samples per question. pass@8 = 0 means every GRPO group would have zero advantage.
Run from challenge_5/: uv run python experiments/passk.py   (~200 calls, ~$0.03)"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).parent))
from calibrate import G  # runs the notebook's setup cells
from questions import QUESTIONS
from track import log_run

K, PER_TERM, TEMP = 8, 4, 1.0
G["llm"] = ChatOpenAI(model=G["CHAT_MODEL"], base_url="https://openrouter.ai/api/v1",
                      api_key=G["os"].environ["OPENROUTER_API_KEY"], temperature=TEMP)  # chat() reads this global


def sample(args):
    term, i, j = args
    q = QUESTIONS[term][i]
    plan = G["chat"]("planner", G["PLANNER"].format(schema=G["SCHEMA"], cases="No past cases."), q)
    out = G["executor"]({"question": q, "plan": plan})
    got = None if out["result"] is None else G["answer_count"](out["result"])
    return {"term": term, "question": q, "sample": j, "answer": got, "pass": got == G["truth"](term)}


jobs = [(t, i, j) for t in QUESTIONS for i in range(PER_TERM) for j in range(K)]
with ThreadPoolExecutor(8) as pool:
    df = pd.DataFrame(pool.map(sample, jobs))
per_q = df.groupby(["term", "question"]).agg(passes=("pass", "sum"), distinct_answers=("answer", "nunique"),
                                             top_answer=("answer", lambda a: a.mode().iat[0] if a.notna().any() else None))
print(per_q, "\npass rate", df["pass"].mean())
ledger = pd.DataFrame(G["LEDGER"])
log_run("planner-pass-at-k", "real", "Without memory, does the planner ever pass when sampled 8 times (is there a GRPO signal)?",
        {"chat_model": G["CHAT_MODEL"], "temperature": TEMP, "k": K, "questions": PER_TERM * 3, "memory": "none"},
        {"pass_rate": round(df["pass"].mean(), 3), "questions_with_any_pass": int((per_q.passes > 0).sum()),
         "questions": len(per_q), "mean_distinct_answers": round(per_q.distinct_answers.mean(), 2),
         "calls": len(ledger), "usd": round(ledger["usd"].sum(), 5)},
        "A question whose 8 samples all fail gives GRPO zero advantage: nothing to learn from.",
        series=df, files={"per_question.txt": per_q.to_string()})
