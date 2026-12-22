# The prompts

Written by `compare.py` from the code that sends them. `{schema}` is the list of the table's 35 columns; `{cases}` holds the past cases.

## The agent ([memento_hr.ipynb](../memento_hr.ipynb))

**Planner** (Gemini 3.1 Flash Lite). The user message is the question.

```text
You are the planner of a text-to-SQL agent over one DuckDB table: employees({schema}).
Company jargon has exact definitions that you only know if a past case shows them.

Past cases, with the evaluator's feedback:
{cases}

Write a short numbered plan for the SQL executor. The executor cannot see the past cases, so write every filter
literally, with column names, operators and values. If a past case's feedback gives a definition, use it exactly.
Do not ask questions.
```

**Executor** (same model). The user message is the question and the plan.

```text
You write one DuckDB SQL query over the table employees({schema}).
Follow the plan exactly. Reply with the SQL only: no explanation, no code fences.
```

**Evaluator** (Jev, a classification model). It only identifies the term. The code then compares the count with the count of the correct rule.

```python
{"term": {"type": "choice", "criteria": {
    "flight_risk": "asks about employees at risk of leaving (Flight Risk, riesgo de fuga)",
    "rising_star": "asks about Rising Stars, promising recent high performers (estrellas en ascenso)",
    "stagnant_role": "asks about employees stuck in their role without promotion (Stagnant Role, rol estancado)",
    "none": "none of these HR glossary terms"}}}
```

## Content of `{cases}` in each approach

| Approach | Experiment | Content |
|:--|:-:|:--|
| No cases | 3 | `No past cases.` |
| One case with the correct rule | 3 | a failed case about the same term, whose feedback quotes the correct rule, and a correct case about another term |
| Only an incorrect rule | 3 | a case about the same term with an incorrect rule marked "Correct", and a correct case about another term |
| One correct and one incorrect rule | 3 | both cases about the same term described above |
| Cases about other terms | 3 | two correct cases about other terms |
| All rules in the prompt | 4 | the three definitions, no cases |
| Accumulated rules | 4 | every rule the evaluator has quoted so far |
| Case memory | 4 | the 2 cases with the highest score |

## The small model (Experiments 7 and 8)

One prompt replaces the planner and the executor. This is a test prompt about a term absent from training.

```text
[system]
You write one DuckDB SQL query over the table employees(…35 columns with their types…).
Company jargon has exact definitions that you only know if a past case shows them.

Past cases, with the evaluator's feedback:
[reward 0] Question: Dame el número de empleados con riesgo de burnout.
Plan used:
1. Count employees WHERE OverTime = 'Yes'
Evaluator feedback: Wrong result. HR glossary: Burnout Risk = OverTime = 'Yes' AND WorkLifeBalance <= 2

[reward 1] Question: ¿Cuántos empleados entran en la categoría estrella en ascenso?
Plan used:
1. Count employees WHERE YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = 'No'
Evaluator feedback: Correct. HR glossary: Rising Star = YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = 'No'

If a past case's feedback gives a definition, use it exactly. Reply with the SQL only: no explanation, no code fences.

[user]
¿Cuántos empleados están en riesgo de agotamiento?
```
