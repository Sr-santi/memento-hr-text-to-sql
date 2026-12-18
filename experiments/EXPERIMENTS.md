# Experiment notebook

This is the long version of the register in [README.md](README.md): for each run, the question it answers, how it works, what was measured, the result and what it teaches. The runs are in the order they were made, because each one answers a doubt the one before it left.

The thread in one paragraph: the agent fixes the PDF test through **memory** (E3). The planner turned out to copy whatever memory shows (E4), and our evaluator turned out to be exact (E5). Those two facts left the Q-network almost nothing to learn. A looped transformer, replay and exploration did not beat plain cosine similarity (E6–E8), and a real run agreed with the simulation (E9).

## Concepts used below

| Term | Meaning here |
|---|---|
| **Case** | One past attempt saved in the bank: question, plan, reward (0/1), feedback. The planner sees K = 2 of them. |
| **Term** | A glossary word: Flight Risk, Rising Star, Stagnant Role. A case is *same-term* if it is about the term of the current question. |
| **Right case** | A same-term case whose text gives the correct rule: a success, or a failure whose feedback quotes the glossary. |
| **Poisoned case** | A same-term case with a wrong rule that the evaluator graded "Correct". Only an evaluator mistake creates one. |
| **Evaluator error *e*** | The share of answers the evaluator grades wrongly. With *e* = 0.3, 3 in 10 rewards are flipped. |
| **Cosine** | Similarity of two embeddings (384 numbers each from MiniLM): 1 = same meaning. The retriever's free, untrained baseline. |
| **Q(s, c)** | The Q-network's estimate that showing case *c* for question *s* leads to reward 1. Trained with BCE loss and Adam. |
| **Credit** | Which (question, case) pairs the reward is used to train. *Course rule*: the new case. *Memento rule*: the cases that were shown. |
| **Oracle** | A retriever that knows which cases are right. It is the best any retriever could do, so it is the yardstick. |
| **Seed** | The number that fixes all random draws of a run. 40 seeds = 40 independent repeats. |
| **Common random numbers** | Every variant gets the same questions and the same dice rolls for one seed, so differences come from the variant, not from luck. |
| **95% CI** | mean ± 1.96 · std / √n over seeds: if two variants' intervals overlap a lot, the data can't tell them apart. |
| **AUC** | The chance that a random right case scores higher than a random poisoned case. 0.5 = no better than a coin, 1.0 = perfect separation. |
| **Replay** | Retraining on old (question, cases shown, reward) records, not only the newest one. Standard in deep RL (DQN). |
| **Exploration** | Sometimes showing cases that aren't the top 2, so the Q-network gets feedback on them too. Done here with Gumbel top-k: add random noise to the scores before taking the top 2. |
| **Looped transformer** | A transformer whose single block is applied several times with the same weights (here 4), with the input added again before each pass. Proposed for iterative reasoning ([Giannou et al., 2023](https://arxiv.org/abs/2301.13196); [Yang et al., 2023](https://arxiv.org/abs/2311.12424)). |
| **Rule of three** | If 0 of n tries fail, the 95% upper bound on the failure rate is about 3/n. |

---

## E1 · toy-sim-policies (2026-12-14, simulated)

**Question.** The bank can be ranked in several ways. Which one lets run 2 of the PDF test succeed?

**How.** The first sketch of the system, before anything was measured. Embeddings were random 64-number vectors: each term got a direction, plus a little noise per question. The planner was a guess: right 95% of the time with a same-term case shown, 10% without. Four retrievers were compared over 200 seeds:
- A: cosine.
- B: the course's Q-network, trained on the new case.
- C: a Q-network trained on the shown cases.
- D: cosine + C.

**Result.**

| Scenario | A cosine | B course Q | C Memento Q | D cosine + Q |
|---|---|---|---|---|
| PDF test, run 2 (empty bank first) | 0.92 | 0.92 | 0.92 | 0.92 |
| Warm bank, Rising Star run 2 | 0.95 | **0.24** | 0.47 | 0.95 |
| 40-question stream, last 10 | 0.95 | 0.95 | 0.95 | 0.95 |

With the cosine retriever, late success fell as the evaluator got worse: 0.95 / 0.87 / 0.81 / 0.74 at 0 / 10 / 20 / 30% errors.

**What it teaches.**
- In the PDF test all four retrievers tie. With 1 case in the bank and K = 2, every case is shown whatever its score (proved in `docs/Memento.lean`).
- Ranking matters only when the bank holds more than K cases. There, the course's training rule hides the case that holds the rule.
- Evaluator errors put a ceiling on success.

**Caveat.** The planner's odds were guesses. E4 measured them.

Files: `docs/memento_sim.py`, [runs/20261214-1700-toy-sim-policies](runs/20261214-1700-toy-sim-policies/).

## E2 · one-adam-step (2026-12-14, unit check)

**Question.** How much does one training step change the Q-network? The course takes exactly one step per question.

**How.** The course's network: question and case embeddings side by side (2 × 1536 numbers) → 512 → 1, 1,573,889 weights, Adam with lr 0.01. We take one step on one pair and read Q before and after, for that pair and for an unrelated one.

**Result.** Reward 0 moves the trained pair from 0.499 to 0.083. The unrelated pair moves from 0.496 to 0.479. Two later steps with reward 1 bring the trained pair back to 0.259, then 0.495.

**What it teaches.**
- Adam's first step moves *every* weight by about lr · sign(gradient), so a single question can swing Q hard for the pair it saw.
- Other pairs barely move.
- With one step per question, Q stays noisy for a long time. E8 measures what that does to the ranking.

Files: `docs/one_step.py`, [runs/20261214-1716-one-adam-step](runs/20261214-1716-one-adam-step/).

## E3 · notebook-pdf-and-warm-bank (2026-12-15, real LLM)

**Question.** Does the real agent pass the PDF test? And with a warm bank, does the course's training rule hurt as E1 predicted?

**How.** `memento_hr.ipynb`, with the real planner and executor (gemini-3.1-flash-lite), Jev plus the glossary SQL as evaluator, and K = 2. Two parts:
1. The PDF test: an empty bank, then the same question twice.
2. A warm bank: 2 Flight Risk and 2 Stagnant Role questions, then Rising Star twice. This part is run in both modes.

**Result.**
- PDF test: run 1 invented a rule and answered 144; run 2 copied the rule from run 1's feedback and answered **30**.
- Warm bank, last question: the course rule answered 67, the Memento rule 30.
- The course's Q ranked the Rising Star case 4th of 5 (Q 0.428), although its cosine was the highest (0.768).
- 44 model calls, US$0.0048.

**What it teaches.**
- Memory alone passes the PDF test.
- With the course's rule, Q learns "was this case a success?" instead of "did showing it help this question?". So it ranks successful cases of other terms first.

Files: `memento_hr.ipynb`, [runs/20261215-1921-notebook-pdf-and-warm-bank](runs/20261215-1921-notebook-pdf-and-warm-bank/).

## E4 · planner-calibration (2026-12-17, real LLM)

**Question.** What does the real planner do with each kind of memory? E1 guessed 95% and 10%; every later simulation needs the real numbers.

**How.** 18 questions per condition, 6 paraphrases for each of the 3 terms. The planner and executor are the notebook's own code, but we choose which 2 cases they see:

| Condition | Cases shown |
|---|---|
| none | no cases |
| other | 2 successes of other terms |
| right | a failed same-term case whose feedback quotes the rule, plus 1 other-term case |
| poison | a same-term case with a wrong rule graded "Correct", plus 1 other-term case |
| mixed | the right case and the poisoned case |

Success means the query's count equals the glossary count. Calls run 6 at a time.

**Result.**

| none | other | right | poison | mixed |
|---|---|---|---|---|
| 0/18 | 0/18 | **18/18** | 0/18 | 17/18 (the miss was a Rising Star question) |

182 calls, US$0.023. By the rule of three, 0/18 means the true rate is under about 17%.

**What it teaches.**
- The planner is all or nothing: it copies the rule it is shown and never finds the company's definition on its own.
- A poisoned case alone leads it astray every time. Next to a right case, the right one wins 17 times out of 18.
- So the retriever's only job is to put one right case in the top 2 and keep poisoned cases out.

![](runs/20261217-1754-planner-calibration/success_by_condition.png)

Files: `calibrate.py`, [runs/20261217-1754-planner-calibration](runs/20261217-1754-planner-calibration/) (`series.csv` has every question, answer and SQL).

## E5 · jev-accuracy (2026-12-17, real LLM)

**Question.** How often does our evaluator get it wrong? In our pipeline the reward is exact once Jev names the right term, so Jev's error rate *is* *e*.

**How.** 30 glossary paraphrases (10 per term) and 6 HR questions that use no glossary term (the expected answer is "none").

**Result.** 36/36 correct, US$0.0003. By the rule of three, the true error rate is under about 8%.

**What it teaches.**
- With an exact evaluator, poisoned cases almost never appear. So our real system runs at *e* ≈ 0, where E7 shows cosine is already close to the best possible ranking.
- The course's LLM judge, which grades the plan against the glossary, was not measured. Its *e* is probably higher.

Files: `jev_accuracy.py`, [runs/20261217-1755-jev-accuracy](runs/20261217-1755-jev-accuracy/).

## E6 · bench-lr-sweep (2026-12-17, simulated)

**Question.** Which Adam learning rate should each Q-network use? Comparing a well-tuned network with a badly tuned one would be unfair.

**How.** This is the setup for E6–E8, called "the bench" (`bench.py`):
- **Stream:** 60 questions; each picks a random term and one of its 10 Spanish paraphrases.
- **Embeddings:** the real MiniLM model. Case text is "Task: question / Plan: …", as in the notebook.
- **Planner:** the measured one from E4. It succeeds with probability 1.0 if a right case is shown, 0.94 if a right and a poisoned case are both shown, and 0 otherwise.
- **Evaluator:** flips the reward with probability *e*.
- **Stored case:** a failure graded 0 still quotes the rule, so it is a right case. A failure graded 1 is a poisoned case.

The sweep itself runs at *e* = 0.3 with 20 seeds. It tries 3 learning rates for the MLP (0.001, 0.003, 0.01) and 3 for the looped transformer (0.0003, 0.001, 0.003).

**Result.** Success on the last 20 questions: MLP 0.880–0.915, looped transformer 0.960–0.970. The differences inside each model are within the noise of 20 seeds. Kept 0.01 for the MLP (the course's value) and 0.001 for the transformer (the usual value).

**What it teaches.** The learning rate isn't what separates the models. Don't spend effort tuning it here.

![](runs/20261217-1757-bench-lr-sweep/lr_sweep.png)

Files: `bench.py sweep`, [runs/20261217-1757-bench-lr-sweep](runs/20261217-1757-bench-lr-sweep/).

## E7 · bench-q-variants (2026-12-17, simulated)

**Question.** Can a better Q-network or a better RL recipe beat cosine retrieval? Candidates: a looped transformer, replay, exploration.

**How.** The bench from E6, 40 seeds, *e* ∈ {0, 0.1, 0.3}, the same streams for every variant. The variants:

| Variant | Score used to rank | Trained on | Extra |
|---|---|---|---|
| oracle | knows which cases are right | – | yardstick |
| cosine | cosine | – | no learning |
| mlp-notebook | Q | the new case (course rule) | 1 step per question |
| mlp-memento | cosine + Q | the shown cases | 1 step per question |
| mlp-replay | cosine + Q | the shown cases | + 4 batches of 32 old records per question |
| mlp-replay-explore | cosine + Q, with noise | the shown cases | replay + Gumbel top-k, τ = 0.1 |
| loop-replay | cosine + Q | the shown cases | looped transformer + replay |
| loop-only-replay | Q only | the shown cases | the transformer gets cosine as an input, so it could learn to use it |
| loop-replay-1pass | cosine + Q | the shown cases | the same transformer run once, not 4 times |

**The looped transformer** (99,649 weights, against 394,241 for the MLP):
- **Input:** a sequence of tokens. The first is the question; then one token per case in the bank, made from the case embedding plus its cosine and stored reward.
- **The loop:** one block (4 attention heads, size 64) is applied 4 times with the same weights. Before each pass the original input is added again: $h \leftarrow \text{block}(h + x)$.
- **Output:** one score per case. Because every case attends to every other, it can compare cases with each other (*listwise*). The MLP looks at one case at a time (*pointwise*).

**Metrics per run:**
- **late success:** the share right on questions 41–60.
- **poison_shown:** the share of questions where a poisoned case was in the top 2.
- **recall_right:** when a right case existed, how often it was shown.
- **AUC:** see Concepts.
- **loss_late:** BCE over the last 20 updates.
- **ms per question:** training time.

**Result.** Late success, mean over 40 seeds (95% CI about ±0.02):

| Variant | e = 0 | e = 0.1 | e = 0.3 |
|---|---|---|---|
| oracle | 1.000 | 1.000 | 1.000 |
| cosine | 0.988 | 0.985 | 0.958 |
| mlp-memento | 0.986 | 0.988 | 0.956 |
| loop-replay | 0.984 | 0.976 | **0.961** |
| loop-replay-1pass | – | – | 0.955 |
| mlp-replay | 0.982 | 0.955 | 0.876 |
| mlp-replay-explore | 0.926 | 0.879 | 0.770 |
| loop-only-replay | 0.716 | 0.570 | 0.412 |
| mlp-notebook (course) | 0.332 | 0.328 | 0.302 |

At *e* = 0.3:
- **Poisoned case shown:** cosine 0.187, loop-replay 0.122.
- **AUC:** cosine 0.39, MLP 0.42, loop 0.51.
- **Training time:** loop 67 ms per question, MLP 1.7 ms.

![](runs/20261217-1801-bench-q-variants/learning_curves.png)

**What it teaches.**
- **The looped transformer ties with cosine.** Running it once instead of 4 times gives the same result (0.955), so the looping does no work here. It shows poisoned cases a bit less often (0.122 vs 0.187), but that doesn't change success.
- **A learned score can't replace cosine** (0.41) after only 60 rewards. Cosine comes free from a model trained on millions of sentences.
- **Replay and exploration hurt.** Replay makes Q confident (values far from 0.5), and a confident but wrong Q overrides cosine. It is wrong because each reward is shared by the 2 cases shown, so the network can't tell which one helped. Exploration shows worse cases on purpose, and with 60 questions there is no time to recover that cost.
- **The course rule fails in every setting.** It learns which cases *succeeded*, not which ones *help this question*, and shows successful cases of the wrong term.
- **Why no network learns here:**
  - A poisoned case and an informative failure have the same question and the same wrong plan. Only the stored grade and feedback differ, and the network's input, question + plan, does not include them. So nothing in the input separates them, and an AUC near 0.5 is what we should expect.
  - The real bottleneck is information, not the size of the network.

Files: `bench.py main`, [runs/20261217-1801-bench-q-variants](runs/20261217-1801-bench-q-variants/) (`table.txt` has every metric).

## E8 · bench-case-text (2026-12-17, simulated)

**Question.** E7 says the network can't see what makes a case bad. What if the case text also holds the evaluator's feedback?

**How.** Same bench and seeds, *e* ∈ {0.1, 0.3}, 3 variants: cosine, mlp-memento, loop-replay. The embedded case text becomes "Task / Plan / Feedback". The feedback reads "Correct. HR glossary: term = rule", "Wrong result. HR glossary: term = rule", or, for a poisoned case, "Correct. The plan matches the HR glossary." The planner reads the same text as before; only the embedding changes.

**Result** (*e* = 0.3):

| Case text | Variant | Late success | Poisoned shown | AUC |
|---|---|---|---|---|
| plan | cosine | 0.958 | 0.187 | 0.39 |
| plan + feedback | cosine | 0.972 | **0.092** | 0.63 |
| plan + feedback | mlp-memento | 0.959 | 0.088 | 0.68 |
| plan + feedback | loop-replay | 0.955 | 0.061 | 0.67 |

**What it teaches.**
- Putting the missing information into the text helps more than any network. The right cases now name the term and the rule, so they look more like the question.
- Poisoned cases are shown half as often, for every retriever. Success rises slightly, within the noise.
- It is a one-line change in `learn`, and it matters only when the evaluator can be wrong.

![](runs/20261217-1804-bench-case-text/case_text.png)

Files: `bench.py case_text`, [runs/20261217-1804-bench-case-text](runs/20261217-1804-bench-case-text/).

## E9 · real-stream-30 (2026-12-17, real LLM)

**Question.** Does the simulation predict the real agent? E6–E8 all rest on it.

**How.** One stream of 30 questions (seed 0), asked to the full real agent once in each mode. The bank starts empty each time. The predictions at *e* = 0, made before the run: memento ≈ 0.90 (the first question of each of the 3 terms fails) and course rule ≈ 0.33.

**Result.**
- **Memento rule: 25/30 (0.83).** It failed on the 3 first-time terms, plus 2 Stagnant Role answers (43 and 242) later on.
- **Course rule: 9/30 (0.30).** It learned Rising Star and then answered 30 every time. It never learned Flight Risk (mostly 237) or Stagnant Role.
- 182 calls, US$0.019, about 4 minutes.

![](runs/20261217-1808-real-stream-30/cumulative.png)

**What it teaches.**
- The simulation got the course rule right (0.33 predicted, 0.30 real) and was a little optimistic for Memento (0.90 vs 0.83).
- The gap is the 2 Stagnant Role misses. The simulation assumes a shown rule is always applied correctly; the real executor sometimes slips. Whether a right case was shown for those 2 wasn't logged, so the cause is not checked.
- The course rule's pattern is the mechanism from E3 at scale. Once Rising Star cases succeed, Q ranks them first for *every* question, so the other terms never see their own rule.

Files: `real_stream.py`, [runs/20261217-1808-real-stream-30](runs/20261217-1808-real-stream-30/) (`series.csv` has every answer).

---

## What we know now, and what we don't

| Known (measured) | Not known |
|---|---|
| The planner copies the shown rule (18/18) and never finds it alone (0/18) | Why 2 real Stagnant Role answers failed with memory available |
| Our evaluator named the right term 36/36 | The course's LLM-judge error rate |
| Cosine is within 0.012 of the oracle when the evaluator is right (simulated) | The best K; behaviour with many look-alike terms or hundreds of cases |
| Looped transformer, replay and exploration don't beat cosine at 60 questions | Whether a learned Q pays off after thousands of questions |
| The course's credit rule loses ~2 of 3 answers (simulated 0.30, real 0.30) | |

**Next experiments that would teach the most:**
1. Log which cases were shown in `real_stream.py`, to explain the 2 Stagnant Role misses.
2. Measure the course's LLM judge the way E5 measured Jev.
3. Add many look-alike glossary terms, so that similar stops meaning useful. That is the only setting where a learned ranking has room to win.

## How to add a run

```python
from track import log_run
log_run("short-name", kind="sim" | "real" | "unit", question="What does this answer?",
        config={...}, metrics={...}, notes="what it means",
        series=dataframe, plots={"name.png": matplotlib_figure}, files={"table.txt": text})
```

Then add its section here: question, how, result, what it teaches, files.
