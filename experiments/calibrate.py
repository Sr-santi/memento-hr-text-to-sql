"""Measures how the real planner + executor react to what memory shows them (real LLM calls, ~$0.02).

Conditions (K = 2 cases shown, as in the notebook):
  none    no cases (empty bank)
  other   2 successful cases of OTHER terms
  right   1 failed same-term case whose feedback quotes the rule + 1 other-term case
  poison  1 same-term case wrongly graded "Correct" (wrong rule, as an LLM judge error) + 1 other-term case
  mixed   the right case + the poisoned case
Success = the query's count equals the glossary count. The success rates feed bench.py's simulated planner.
Run from challenge_5/: uv run python experiments/calibrate.py
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from questions import QUESTIONS, WRONG_RULE
from track import log_run

# ponytail: run the notebook's own setup cells (agents, prompts, DuckDB) instead of copying them; move to a module if a 3rd user appears
NB = json.load(open("memento_hr.ipynb"))
G: dict = {"display": print}
for cell in NB["cells"]:
    src = "".join(cell["source"])
    if cell["cell_type"] == "markdown" and src.startswith("## 5."):
        break
    if cell["cell_type"] == "code":
        exec(src, G)

N_PER_TERM = 6  # questions 0..5 per term are asked; 6..9 are the stored cases' questions
TERMS = list(QUESTIONS)


def case(term, kind, i):
    q = QUESTIONS[term][6 + i % 4]
    if kind == "right":   # a failed attempt; the exact evaluator's feedback quotes the rule
        return {"question": q, "reward": 0.0, "plan": f"1. Count employees WHERE {WRONG_RULE[term]}",
                "feedback": f"Wrong result. HR glossary: {term} = {G['GLOSSARY'][term]}"}
    if kind == "poison":  # a wrong plan the judge called correct
        return {"question": q, "reward": 1.0, "plan": f"1. Count employees WHERE {WRONG_RULE[term]}",
                "feedback": "Correct. The plan matches the HR glossary."}
    return {"question": q, "reward": 1.0, "plan": f"1. Count employees WHERE {G['GLOSSARY'][term]}",  # "ok": a success
            "feedback": f"Correct. HR glossary: {term} = {G['GLOSSARY'][term]}"}


def shown(term, cond, i):
    others = [t for t in TERMS if t != term]
    return {"none": [], "other": [case(others[0], "ok", i), case(others[1], "ok", i)],
            "right": [case(term, "right", i), case(others[i % 2], "ok", i)],
            "poison": [case(term, "poison", i), case(others[i % 2], "ok", i)],
            "mixed": [case(term, "right", i), case(term, "poison", i + 1)]}[cond]


def attempt(args):
    term, cond, i = args
    question = QUESTIONS[term][i]
    cases = "\n\n".join(G["case_text"](c) for c in shown(term, cond, i)) or "No past cases."
    plan = G["chat"]("planner", G["PLANNER"].format(schema=G["SCHEMA"], cases=cases), question)
    out = G["executor"]({"question": question, "plan": plan})
    got = None if out["result"] is None else G["answer_count"](out["result"])
    return {"term": term, "condition": cond, "question": question, "answer": got, "truth": G["truth"](term),
            "success": got == G["truth"](term), "sql": out["sql"]}


if __name__ == "__main__":
    jobs = [(t, c, i) for c in ("none", "other", "right", "poison", "mixed") for t in TERMS for i in range(N_PER_TERM)]
    with ThreadPoolExecutor(6) as pool:
        df = pd.DataFrame(pool.map(attempt, jobs))
    rates = df.groupby("condition")["success"].agg(["mean", "size"])
    by_term = df.pivot_table(index="condition", columns="term", values="success", aggfunc="mean").round(2)
    ledger = pd.DataFrame(G["LEDGER"])
    print(rates, "\n", by_term, "\n", ledger.groupby("who")[["usd"]].sum())
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    order = ["none", "other", "right", "poison", "mixed"]
    ax.bar(order, rates.loc[order, "mean"], color=["#999", "#999", "#18794a", "#c8341a", "#a8551b"])
    ax.set_ylim(0, 1); ax.set_ylabel("success rate"); ax.set_title(f"Planner success by what memory shows (n={N_PER_TERM * 3} each)")
    log_run("planner-calibration", "real", "How often does the real planner get it right for each memory condition?",
            {"chat_model": G["CHAT_MODEL"], "K": 2, "questions_per_condition": N_PER_TERM * 3, "temperature": 0,
             "conditions": __doc__.split("Conditions")[1].split("Success")[0].strip()},
            {f"p_{c}": round(rates.loc[c, "mean"], 3) for c in order} | {"calls": len(ledger), "usd": round(ledger["usd"].sum(), 5),
             "by_term": by_term.to_dict()},
            "Measured success rates; bench.py uses them as the simulated planner's probabilities.",
            series=df, plots={"success_by_condition.png": fig})
