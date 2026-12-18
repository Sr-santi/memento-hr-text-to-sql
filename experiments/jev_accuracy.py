"""How often does Jev name the right glossary term? Its errors are the evaluator error rate e of our pipeline (~$0.001).
Run from challenge_5/: uv run python experiments/jev_accuracy.py"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from calibrate import G  # runs the notebook's setup cells
from questions import QUESTIONS
from track import log_run

NONE = ["¿Cuántos empleados trabajan en Ventas?", "¿Cuál es el salario medio por departamento?",
        "¿Cuántos empleados hacen horas extra?", "¿Cuántas mujeres hay en la empresa?",
        "¿Cuántos empleados viajan con frecuencia?", "Edad media de los empleados de I+D."]
items = [(q, t) for t, qs in QUESTIONS.items() for q in qs] + [(q, None) for q in NONE]
with ThreadPoolExecutor(6) as pool:
    got = list(pool.map(lambda it: G["glossary_term"](it[0]), items))
df = pd.DataFrame([{"question": q, "expected": t, "got": g, "ok": t == g} for (q, t), g in zip(items, got)])
print(df[~df.ok], "\naccuracy", df.ok.mean())
ledger = pd.DataFrame(G["LEDGER"])
log_run("jev-accuracy", "real", "How often does Jev name the right glossary term (the evaluator error rate e)?",
        {"model": G["JEV"], "glossary_questions": 30, "none_questions": len(NONE)},
        {"accuracy": round(df.ok.mean(), 3), "errors": int((~df.ok).sum()), "n": len(df),
         "usd": round(ledger[ledger.who == "evaluator (Jev)"]["usd"].sum(), 6)},
        "Each wrong term gives a wrong reward and quotes the wrong rule in the stored feedback.", series=df)
