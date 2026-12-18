"""Spanish paraphrases per glossary term, and a plausible wrong rule per term (what the planner invents without memory).
Wrong rules for Rising Star and Flight Risk are the ones the planner actually wrote in memento_hr.ipynb on 2026-12-15 (144 and 237)."""

QUESTIONS = {
    "Rising Star": [
        "¿Cuántos empleados son estrellas en ascenso?",
        "Dame el número de estrellas en ascenso.",
        "¿Cuántas estrellas en ascenso tiene la empresa?",
        "Cuenta los empleados que son estrellas en ascenso.",
        "¿Qué cantidad de empleados califican como estrella en ascenso?",
        "Número total de rising stars en la plantilla.",
        "¿Cuántos talentos en ascenso tenemos?",
        "Necesito saber cuántas estrellas emergentes hay entre los empleados.",
        "¿Cuántos empleados entran en la categoría estrella en ascenso?",
        "Cantidad de empleados considerados estrellas en ascenso.",
    ],
    "Flight Risk": [
        "¿Cuántos empleados están en riesgo de fuga?",
        "Dame el número de empleados con riesgo de fuga.",
        "¿Cuántos empleados tienen riesgo de fuga?",
        "Cuenta los empleados en riesgo de fuga.",
        "¿Qué cantidad de empleados son flight risk?",
        "Número total de empleados con alto riesgo de irse.",
        "¿Cuántas personas de la plantilla están en riesgo de fuga?",
        "Necesito el conteo de empleados en riesgo de fuga.",
        "¿Cuántos empleados califican como riesgo de fuga?",
        "Cantidad de empleados con riesgo de abandonar la empresa.",
    ],
    "Stagnant Role": [
        "¿Cuántos empleados tienen un rol estancado?",
        "Cuenta los empleados en rol estancado.",
        "¿Cuántos empleados están estancados en su puesto?",
        "Dame el número de empleados con rol estancado.",
        "¿Qué cantidad de empleados tienen el rol estancado?",
        "Número total de empleados en un rol estancado.",
        "¿Cuántas personas llevan tiempo estancadas en su rol?",
        "Necesito el conteo de empleados con rol estancado.",
        "¿Cuántos empleados califican como rol estancado?",
        "Cantidad de empleados estancados sin promoción.",
    ],
}

WRONG_RULE = {
    "Rising Star": "PerformanceRating = 4 AND YearsSinceLastPromotion <= 1",
    "Flight Risk": "Attrition = 'Yes'",
    "Stagnant Role": "YearsSinceLastPromotion > 5",
}

# ── Test-only material (adapter v2, 2026-12-18). Never shown during training or used for any choice. ──
# Same 3 terms, different thresholds quoted in the feedback: does the model copy the rule it is shown,
# or the rule it memorised in training? Counts on the HR CSV: Flight Risk 14 (was 6), Rising Star 59 (was 30),
# Stagnant Role 162 (was 181), so copying the old rule fails.
CHANGED_RULE = {
    "Rising Star": "YearsAtCompany <= 4 AND PerformanceRating = 4 AND Attrition = 'No'",
    "Flight Risk": "PerformanceRating = 4 AND MonthlyIncome < 8000 AND TrainingTimesLastYear <= 1",
    "Stagnant Role": "YearsInCurrentRole > 7 AND YearsSinceLastPromotion > 3",
}
# Terms the model never trained on: rule, wrong first attempt, 4 questions. Counts: 126, 328, 112.
NEW_TERMS = {
    "Burnout Risk": ("OverTime = 'Yes' AND WorkLifeBalance <= 2", "OverTime = 'Yes'", [
        "¿Cuántos empleados están en riesgo de agotamiento?",
        "Dame el número de empleados con riesgo de burnout.",
        "Cuenta los empleados en riesgo de agotamiento.",
        "¿Qué cantidad de empleados tiene riesgo de agotamiento?"]),
    "Loyal Veteran": ("YearsAtCompany >= 10 AND Attrition = 'No'", "YearsAtCompany >= 10", [
        "¿Cuántos veteranos leales hay en la empresa?",
        "Dame el número de veteranos leales.",
        "Cuenta los empleados que son veteranos leales.",
        "¿Cuántos empleados califican como veteranos leales?"]),
    "Underpaid Senior": ("JobLevel >= 3 AND MonthlyIncome < 10000", "MonthlyIncome < 5000", [
        "¿Cuántos seniors mal pagados tenemos?",
        "Dame el número de empleados senior mal pagados.",
        "Cuenta los seniors mal pagados.",
        "¿Qué cantidad de empleados son seniors mal pagados?"]),
}
