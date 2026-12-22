# Experiment notebook

This is the long version of the register in [README.md](README.md): for each run, the question it answers, how it works, what was measured, the result and what it teaches. The runs are in the order they were made, because each one answers a doubt the one before it left.

The thread in one paragraph: the agent fixes the PDF test through **memory** (E3). The planner turned out to copy whatever memory shows (E4), and our evaluator turned out to be exact (E5). Those two facts left the Q-network almost nothing to learn. A looped transformer, replay and exploration did not beat plain cosine similarity (E6–E8), and a real run agreed with the simulation (E9).

Second round (2026-12-18), prompted by Hugging Face's [harness adapters](https://huggingface.co/blog/qwen4-harness-adapters): instead of learning *which memories to show*, train the LLM itself inside the harness (LoRA weights + GRPO, base model frozen). E10, E11, E13 and E14 test that on a laptop, and E12 compares other ways of carrying the glossary to the planner. Short version: GRPO gets **no signal** at cold start (0 passes in 96 samples, E10). With memory a small model gets a weak signal (E11), but training it on this laptop stalled (E13) and then crashed the machine (E14). On a cloud T4, GRPO taught the small model to use the rule its memory shows (E15–E16). A split audit then found two leaks, and both were re-tested cleanly: no learned Q-network beats cosine on fresh seeds (E17), and on clean test sets the adapter copies even changed rules (18/18) and rules for new terms (35/36), over 3 seeds, while staying at 0 without memory (E18–E19). The simplest option, putting every lesson learned so far in the prompt, beat retrieval on the real stream (E12).

Third round (2026-12-22): can the adapter train asynchronously, on samples written by slightly older weights? E20 checks whether our earlier runs already had that kind of error (a mild one, from the sampler settings). E21 trains on samples 0, 2 and 8 steps late: 2 is safe, 8 breaks training.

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
| **Harness adapter** | Small LoRA weights trained with RL *inside* the agent's harness (its prompts, tools, verifier) while the base model stays frozen ([HF blog, 2026-12-18](https://huggingface.co/blog/qwen4-harness-adapters)). |
| **LoRA** | Low-rank adaptation: add two thin matrices next to each weight matrix and train only those (here about 1% of the weights). |
| **GRPO** | Group relative policy optimization: sample G answers to the same prompt, reward each, push up the ones above the group mean and down the ones below. Advantage $A_i = r_i - \bar r$ (Dr. GRPO form, no division by the std). If all G get the same reward, every $A_i = 0$ and nothing is learned. |
| **Off-policy** | Training on samples that a different version of the model wrote (older weights, or other sampling settings). GRPO assumes the samples come from the model being updated. |
| **Late by N steps** | The samples used at step t were written by the weights of step t − N. Async RL makes samples late because writing and training run at the same time. |
| **ESS** | Effective sample size: the share of a batch that still counts after down-weighting answers the current model would no longer write. 1 = all of it. |
| **pass@k** | Whether at least one of k samples is right. For GRPO, a question with pass@k = 0 gives zero learning signal. |
| **Rule of three** | If 0 of n tries fail, the 95% upper bound on the failure rate is about 3/n. |


## How we test: data, splits and accuracy

![](overview.png)

**What the "dataset" is.** The HR CSV (1,470 employees) is the *database* the SQL runs on. No model learns from its rows, and every answer is a count over the whole table, so splitting the rows into train and test would mean nothing. What models learn from are **questions**: 3 glossary terms × 10 Spanish paraphrases (`questions.py`), and, in the bench, random **streams** of them driven by a **seed**. So the splits are over questions and seeds.

**Accuracy.** An answer is right when the count its SQL returns equals the count of the glossary rule. No partial credit:

$$\text{acc} = \frac{1}{n}\sum_{j=1}^{n} \mathbb{1}\left[\hat y_j = y_j\right]$$

- $n$: number of questions asked;
- $\hat y_j$: the count returned by the model's SQL for question $j$;
- $y_j$: the count of the glossary rule (Flight Risk 6, Rising Star 30, Stagnant Role 181);
- $\mathbb{1}[\cdot]$: 1 if true, 0 if false.

*Greedy* accuracy uses the model's single most likely answer. *pass@8* is the share of questions where at least one of 8 random samples is right. *Sample rate* is the share of all samples that are right.

**How sure is a small number?** With few questions we report a 95% Wilson interval:

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \qquad z = 1.96$$

where $\hat p$ is the measured accuracy and $n$ the number of questions. It stays inside [0, 1] and is honest at 0/n and n/n, where the usual $\hat p \pm 1.96\sqrt{\hat p(1-\hat p)/n}$ collapses to a width of zero.

| Result | Right | Accuracy | 95% interval |
|---|---|---|---|
| E5 Jev names the term | 36/36 | 100% | 90%–100% |
| E4 planner, right rule shown | 18/18 | 100% | 82%–100% |
| E4 planner, right + poisoned shown | 17/18 | 94% | 74%–99% |
| E9 Memento, real stream | 25/30 | 83% | 66%–93% |
| E9 course rule, real stream | 9/30 | 30% | 17%–48% |
| E12 glossary in prompt | 30/30 | 100% | 89%–100% |
| E12 lessons notes | 27/30 | 90% | 74%–97% |
| E10 sampled answers without memory | 0/96 | 0% | 0%–4% |
| E16 "held-out", rule shown, after training (leaky, see below) | 12/12 | 100% | 76%–100% |
| E19 test, rule shown, 3 seeds pooled | 18/18 | 100% | 82%–100% |
| E19 test, changed rule shown | 18/18 | 100% | 82%–100% |
| E19 test, new term shown | 35/36 | 97% | 86%–100% |
| E19 test, no memory | 0/18 | 0% | 0%–18% |
| E21 test, rule shown, fresh or 2 steps late (each) | 72/72 | 100% | 95%–100% |
| E21 test, rule shown, 8 steps late | 34/72 | 47% | 36%–59% |
| E21 test, rule shown, 8 steps late, corrected | 48/72 | 67% | 55%–76% |

**Which data each run learned from, chose with, and was scored on.** We audited every run for this (2026-12-18). Two runs had a leak, and both now have a clean re-test.

| Run | What learns | Learns from | Choices made on | Scored on | Clean? |
|---|---|---|---|---|---|
| E4, E5, E10, E11, E15 | nothing (evaluation only) | – | – | fixed question sets | yes |
| E9, E12 real streams | memory, online | each answered question, *after* it is scored | nothing | the same stream, answer first, learn after (test-then-train) | yes |
| E6 → E7 bench | Q-network, online | test-then-train inside each stream | learning rate, on seeds 0–19 (E6) | seeds 0–39 (E7) | **no**: 20 of the 40 test seeds chose the learning rate. Re-tested on seeds 1000–1039 in E17 |
| E16 adapter | LoRA weights | paraphrases 0–5 | nothing (steps and lr fixed in advance) | paraphrases 6–9 | **no**: training prompts quoted paraphrases 6–9 inside the memory cases, and test used the same 3 rules. Re-done in E18–E19 |
| E18–E19 adapter v2 | LoRA weights | paraphrases 0–5 | checkpoint, on paraphrases 6–7 | paraphrases 8–9, changed rules, new terms | yes; `adapter.py check` asserts no prompt quotes another split |
| E20 sampler check | nothing (evaluation only) | – | – | 8 training questions × 8 samples | yes |
| E21 late samples | LoRA weights | paraphrases 0–5 | nothing (last step; steps and lr fixed in advance) | same test sets as E19 | yes |

![](../docs/exp/splits.png)

## Formal results

Proved in Lean 4 (`docs/Memento.lean`, checked with `lean docs/Memento.lean`, no Mathlib), or derived by hand where real numbers are needed.

**1. Retrieval ignores the Q-network while the bank is small** (`retrieval_ignores_scores`). If the bank holds $|B| \le K$ cases, the top $K$ by any score is the whole bank. So no Q-network can change what the planner sees until the bank holds more than $K = 2$ cases. This is why the PDF test (run 2 has a bank of 1) is fixed by memory alone (E3).

**2. GRPO advantages sum to zero** (`adv_sum_zero`). For a group of $G$ samples with rewards $r_1,\dots,r_G$ and mean $\bar r = \frac1G\sum_i r_i$, the advantage is $A_i = r_i - \bar r$. Then

$$\sum_{i=1}^{G} A_i = \sum_{i=1}^{G} r_i - G\,\bar r = 0.$$

The update only moves probability from the worse samples to the better ones in the same group. (Lean works over integers, so it uses $G\cdot A_i = G r_i - \sum_j r_j$, which has the same signs and zeros.)

**3. A group with equal rewards teaches nothing** (`adv_equal_rewards`, `zero_update`, `no_right_sample_no_learning`). The policy gradient is

$$\nabla_\theta J = \frac{1}{G}\sum_{i=1}^{G} A_i\, \nabla_\theta \log \pi_\theta(y_i \mid x)$$

- $\theta$: the LoRA weights; $x$: the prompt; $y_i$: the $i$-th sampled SQL; $\pi_\theta(y_i \mid x)$: its probability under the model.

If $r_1 = \dots = r_G$ then every $A_i = 0$, so $\nabla_\theta J = 0$ whatever the per-sample gradients are. Consequence for E10: with no memory, 0 of 96 samples were right, so every group is all zeros and **no number of GRPO steps can ever change the model**. That is why the code skips the backward pass for such groups (172 of E16's 200 steps).

**4. How often a group has signal** (by hand). If each sample is right with probability $p$, independently, a group of $G$ has mixed rewards with probability

$$P(\text{signal}) = 1 - p^G - (1-p)^G.$$

Check against E15–E16: before training, with memory, the sample rate was $p = 0.054$ (E15). With $G = 8$ that predicts $1 - 0.054^8 - 0.946^8 = 0.36$. In E16's first 60 steps, 21 of 60 groups updated (0.35). As training pushes $p$ toward 1, $(1-p)^G \to 0$ but $p^G \to 1$, so the signal fades again: the late steps of E16 rarely updated.

**5. What 0 of 96 rules out** (rule of three, by hand). If the true sample success rate were $p \ge 3/96$, the chance of seeing 0 right in 96 independent samples would be

$$(1-p)^{96} \le e^{-96p} \le e^{-3} \approx 0.05.$$

So with 95% confidence the planner without memory is right in fewer than about 3.1% of samples (E10).

![](../docs/exp/grpo.png)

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

![](runs/20261214-1700-toy-sim-policies/policies.png)

Files: `docs/memento_sim.py`, [runs/20261214-1700-toy-sim-policies](runs/20261214-1700-toy-sim-policies/).

## E2 · one-adam-step (2026-12-14, unit check)

**Question.** How much does one training step change the Q-network? The course takes exactly one step per question.

**How.** The course's network: question and case embeddings side by side (2 × 1536 numbers) → 512 → 1, 1,573,889 weights, Adam with lr 0.01. We take one step on one pair and read Q before and after, for that pair and for an unrelated one.

**Result.** Reward 0 moves the trained pair from 0.499 to 0.083. The unrelated pair moves from 0.496 to 0.479. Two later steps with reward 1 bring the trained pair back to 0.259, then 0.495.

**What it teaches.**
- Adam's first step moves *every* weight by about lr · sign(gradient), so a single question can swing Q hard for the pair it saw.
- Other pairs barely move.
- With one step per question, Q stays noisy for a long time. E8 measures what that does to the ranking.

![](runs/20261214-1716-one-adam-step/q_per_step.png)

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

![](runs/20261215-1921-notebook-pdf-and-warm-bank/answers.png)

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

![](runs/20261217-1755-jev-accuracy/accuracy_by_term.png)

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
- **Update 2026-12-18 (E12):** now checked, and the guess above was wrong. E12 repeated the stream with logging of the shown cases. Memento again scored 25/30, again with 2 late Stagnant Role misses (steps 8 and 28), and both times the retriever showed **two Flight Risk cases** while Stagnant Role cases were in the bank. So it is a ranking error, not an executor slip: "Necesito el conteo de empleados con rol estancado" looks more like "…en riesgo de fuga" than like the Stagnant Role cases. The simulation missed it because its case texts were cleaner than real LLM plans.
- The course rule's pattern is the mechanism from E3 at scale. Once Rising Star cases succeed, Q ranks them first for *every* question, so the other terms never see their own rule.

Files: `real_stream.py`, [runs/20261217-1808-real-stream-30](runs/20261217-1808-real-stream-30/) (`series.csv` has every answer).


## E10 · planner-pass-at-k (2026-12-18, real LLM)

**Question.** Could we train the planner LLM itself with RL, as a harness adapter does, to learn the glossary? GRPO only learns from a group of samples where some pass and some fail. So: without memory, does the planner *ever* get it right if we sample it many times?

**How.** The real planner + executor, no memory, temperature 1 (instead of 0) so the samples differ. 12 questions (4 per term) × 8 samples = 96 attempts. We count passes and how many different answers each question produced.

**Result.** **0 passes out of 96.** The samples were varied, about 4.8 different answers per question, but never the company definition. Flight Risk gave 237 every time (`Attrition = TRUE`). 194 calls, US$0.033.

**What it teaches.**
- At cold start every GRPO group is all zeros, so every advantage is 0 and the gradient is exactly zero. RL on the model can't discover company jargon from a 0/1 reward. It needs the rule to appear *somewhere* first: in memory, in the prompt, or in examples.
- This matches the blog: it drops tasks the base model never solves at an effort and keeps only 10% of them, because they carry no signal.
- Memento works here because the evaluator's *feedback text* carries the rule. That is far more information than a single 0/1.

![](runs/20261218-0608-planner-pass-at-k/samples.png)

Files: `passk.py`, [runs/20261218-0608-planner-pass-at-k](runs/20261218-0608-planner-pass-at-k/) (`per_question.txt`).

## E11 · adapter-base-model (2026-12-18, local model)

**Question.** We can't train LoRA weights on the hosted planner (gemini-3.1-flash-lite is an API). Could we use a small open model that runs on the laptop? And does it give GRPO any signal?

**How.** `Qwen/Qwen2.5-Coder-0.5B-Instruct` (494M weights, Apache-2.0) on the Mac's GPU (MPS). It writes the SQL directly from the schema, the memory and the question. All 30 paraphrases, two memory conditions as in E4 ("none", and "right": a same-term failed case quoting the rule + one other-term success). Greedy answer + 8 samples at temperature 1.

**Result.**

| Memory | Greedy right | pass@8 (any of 8 right) | Samples right |
|---|---|---|---|
| none | 0/30 | 0/30 | 0% |
| right | 0/30 | 7/30 | 2.9% |

67 s for 540 answers.

**What it teaches.**
- Without memory: no signal, as in E10.
- With the rule shown, the small model usually copies the *failed plan* of the case instead of the rule in its feedback (e.g. `WHERE YearsSinceLastPromotion > 5` for Stagnant Role).
- The 7 questions where some sample passes are exactly what GRPO can learn from: "use the feedback's rule, not the failed plan". A harness adapter can only teach how to *use the harness*, not facts the harness never shows.

![](runs/20261218-0610-adapter-base-model/base_rates.png)

Files: `adapter.py base`, [runs/20261218-0610-adapter-base-model](runs/20261218-0610-adapter-base-model/).

## E12 · real-stream-approaches (2026-12-18, real LLM)

**Question.** Other ways to get the glossary to the planner, compared on the same 30-question stream as E9:
- **memento:** retrieval with cosine + Q, a repeat of E9, this time logging which cases were shown.
- **glossary:** no memory; the whole glossary is in the planner's prompt. This is the ceiling for anything that "knows" the glossary, whether prompted or fine-tuned in.
- **notes:** no retrieval; the planner sees every distinct rule the evaluator has quoted so far, a growing list of lessons. It is the simplest form of the reflection or prompt-optimization ideas (Reflexion, GEPA, DSPy).

**Result.**

| Mode | Right | Failures |
|---|---|---|
| glossary in prompt | **30/30** | none |
| notes (all lessons) | **27/30** | the first question of each term (steps 1–3) |
| memento (retrieval) | 25/30 | steps 1–3, plus steps 8 and 28 (Stagnant Role) |

272 calls, US$0.028. memento's score repeats E9 exactly (25/30, same steps failing).

**What it teaches.**
- **Memento's 2 extra misses are retrieval errors.** Both times the top 2 were Flight Risk successes while Stagnant Role cases were in the bank. Cosine on real LLM plan text, plus a Q that favours successful cases, ranked "…en riesgo de fuga" above the Stagnant Role cases. The simulation (E7) missed this because its case texts were cleaner.
- **Notes beat retrieval** on this task. Three terms make three short lessons, so the planner can read all of them and no ranking can go wrong. Retrieval only pays off when the lessons no longer fit in the prompt: many terms, or long feedback.
- **The glossary in the prompt solves everything**, but it removes the learning the challenge asks for. Notes reach the same place after one failure per term.

Files: `real_stream.py memento glossary notes`, [runs/20261218-0614-real-stream-approaches](runs/20261218-0614-real-stream-approaches/) (`series.csv` has the shown cases and SQL per step).

## E13 · adapter-trl-attempt (2026-12-18, unit check)

**Question.** Can we train the harness adapter with the blog's tooling (TRL's GRPO trainer + LoRA) on this laptop?

**How.** TRL 1.20 `GRPOTrainer`, LoRA r = 16 on all linear layers, Dr. GRPO loss, no KL, the model from E11, memory = right. Tried 16 completions × 160 tokens per step, then 8 × 96 with gradient checkpointing.

**Result.** **No step finished** in 7 minutes, either way. Profiling one step by hand:
- generating 8 answers took 2.6 s and the forward pass 0.3 s;
- **one backward pass took 70 s (float32) to 99 s (bf16)** on the M5 GPU;
- loading the model took 175 s when free memory had dropped to 11%.

**What it teaches.**
- On this machine the cost is the backward pass, and memory is the binding limit.
- Replaced TRL with a 40-line GRPO loop in `adapter.py`. It computes logits only for the answer tokens (the 151,936-word output layer was the memory hog). It also skips the backward pass when all 8 samples get the same reward, because that update is exactly zero. With a 2.9% sample pass rate, most steps then cost only the 2.6 s of generation.

![](runs/20261218-0630-adapter-trl-attempt/step_timing.png)

Files: [runs/20261218-0630-adapter-trl-attempt](runs/20261218-0630-adapter-trl-attempt/).

## E14 · adapter-grpo-right-crash (2026-12-18, incident)

**Question.** The Mac restarted during the 30-step GRPO run. Did our experiment cause it?

**How.** We read the panic report (`/Library/Logs/DiagnosticReports/Retired/panic-full-2026-12-18-065644.0002.panic`), the reset report, `pmset -g log` and `last reboot`.

**Result.**
- Panic: *"Sleep transition timed out after 35 seconds while entering darkwake on way to sleep"*. Boot faults `wdog` (watchdog reset).
- Timeline:
  - 06:40: the run started.
  - 06:51:40: the display turned off (10 min idle).
  - about 06:53:40: the system tried to sleep, 1 minute later per `sleep 1`.
  - 06:54:15: kernel panic.
  - 06:56: the restart was logged.
- Memory at the panic: **14 MB free**, 8.6 GB wired (GPU memory is wired), 4.2 GB compressed. Two python3.12 processes each mapped about 16 GB.
- The training log was in `/private/tmp`, which a reboot clears. No step survived.

**What it teaches.**
- **Most likely yes.** The training held the GPU and nearly all memory. When macOS tried to sleep, it couldn't park everything within 35 s, and the watchdog restarted the machine. The report does not name the driver that blocked, so this is the most likely chain, not a proven one.
- **Guards now in `adapter.py`, `guard()`, run before any GPU work:**
  1. re-run under `caffeinate -i`, which blocks idle sleep until the job exits;
  2. refuse to start below 6 GB free + inactive memory;
  3. cap PyTorch's GPU memory at 50% (`torch.mps.set_per_process_memory_fraction`), so an overrun stops with an out-of-memory error instead of starving the system;
  4. write progress to `runs/_adapters/progress-*.csv` after every step, outside `/private/tmp`.
- Right after the restart, the free-memory check read 4.4 GB, so it refuses to run until other apps are closed.

![](runs/20261218-0654-adapter-grpo-right-crash/timeline_memory.png)

Files: [runs/20261218-0654-adapter-grpo-right-crash](runs/20261218-0654-adapter-grpo-right-crash/).

## E15 · adapter-base-model on a cloud T4 (2026-12-18, local model in the cloud)

**Question.** The same before-training check as E11, now on the GPU the training will use (Hugging Face Jobs, `t4-small`, Tesla T4). It gives the baseline for E16 on the same hardware.

**How.** `hf_job.py` runs `adapter.py base` in the job. One difference from E11: float16 instead of bfloat16, because the T4 doesn't support bf16. Git commit `d79d039`.

**Result.**

| Memory | Greedy right | pass@8 | Samples right |
|---|---|---|---|
| none | 0/30 | 0/30 | 0% |
| right | 1/30 | 10/30 | 5.4% |

It took 92 s.

**What it teaches.** The same picture as on the Mac (E11: 0, 7/30, 2.9%). The small differences come from float16 vs bf16 and from random sampling. It is a weak but real signal with memory, and none without.

![](runs/20261218-1531-adapter-base-model/base_rates.png)

Files: [runs/20261218-1531-adapter-base-model](runs/20261218-1531-adapter-base-model/).

## E16 · adapter-grpo-right (2026-12-18, local model in the cloud)

**Question.** The harness adapter itself. Does GRPO + LoRA teach the small model to use what the harness shows it, and does that carry over to paraphrases it never trained on?

**How.**
- **Training:** the minimal GRPO loop from E13, 200 steps. Each step takes 1 training question (paraphrases 0–5, so 18 questions) with memory = right, 8 samples at temperature 1, and reward 1 if the SQL count is right. The advantage is reward minus the group mean. One AdamW step (lr 1e-4) on the LoRA weights (r = 16, all linear layers), no KL. The update is skipped when all 8 samples get the same reward.
- **After training:** greedy answers and pass@8 on the 12 held-out paraphrases (6–9) and on the 18 training ones, with and without memory.
- **Where:** Hugging Face Jobs `t4-small`, job `6b25512fb24e6835cb57bbec`, commit `d79d039`.
- **Time and cost:** 17.7 min from start to finish (10.3 of them training), at US$0.0067 per minute, so **about US$0.12**.

**Result.**

| Steps | 1–20 | 21–40 | 41–60 | 61–80 | 81–140 | 141–200 |
|---|---|---|---|---|---|---|
| Mean reward | 0.11 | 0.34 | 0.75 | 0.98 | 1.00 | 0.98–0.99 |
| Steps that updated | 5 | 8 | 8 | 1 | 0 | 6 |

| After training | Greedy right | pass@8 | Samples right |
|---|---|---|---|
| held-out, memory = right | **12/12** | 12/12 | 96.9% |
| train, memory = right | 18/18 | 18/18 | 98.6% |
| held-out, no memory | 0/12 | 1/12 | 1.0% |
| train, no memory | 0/18 | 0/18 | 0% |

![](runs/20261218-1546-adapter-grpo-right/reward.png)

**What it teaches.**
- **The adapter works for what it can learn.** Greedy accuracy with memory went from 1/30 (E15) to 30/30, including the 12 paraphrases it never saw. Only **28 of the 200 steps** changed the weights; the rest had all-equal rewards, so their update was zero. After about step 75, nearly every group was all right, so learning stopped by itself. GRPO stops once there is nothing left to contrast.
- **It learned to use the harness, not the glossary.** Without memory it is still 0 greedy. It learned the behaviour E11 showed it lacked: take the rule from the feedback, not the failed plan. This is the blog's idea at small scale: the adapter tunes the model to *its* harness.
- **Together with E10, this marks the line.** RL on the model can sharpen a behaviour that already happens sometimes (5% of samples). It can't create knowledge that never shows up in a sample (0/96 without memory). Memory provides the knowledge, and the adapter makes a small model use it reliably.
- **Correction (same day, split audit):** the "held-out" wordings were not unseen. During training, the memory case in each prompt quoted a paraphrase from 6–9 (`case_text` used `QUESTIONS[term][6 + i % 4]`), so the test wordings appeared in training prompts, as case text but not as the question. No setting was tuned on them, but the test is not clean. E18–E19 redo it with separate train, validation and test splits.
- **Caveat:** the held-out questions are new wordings of the same 3 rules. The model may have learned "when the case mentions Rising Star, write *this* rule" rather than "copy whatever rule the feedback states". The test: evaluate with a changed glossary (new thresholds) shown in the feedback. If it copies the new rule, it really reads the feedback.

![](runs/20261218-1546-adapter-grpo-right/before_after.png)

Files: `hf_job.py`, `hf_pull.py`, [runs/20261218-1546-adapter-grpo-right](runs/20261218-1546-adapter-grpo-right/) (`series.csv`: each step's reward and whether it updated; `eval.csv`: every greedy SQL). The LoRA weights (about 35 MB) are in `runs/_adapters/lora-right` (git-ignored) and in the bucket `hf://buckets/santiRios/memento-hr-runs`.

## E17 · bench-test-fresh-seeds (2026-12-18, simulated test split)

**Question.** E6 picked each Q-network's learning rate on seeds 0–19, and E7 then reported seeds 0–39. Half of E7's "test" seeds helped choose the settings. Do E7's conclusions hold on seeds that never influenced any choice?

**How.** `bench.py test`: the same code and settings as E7 (learning rates frozen from E6), evaluator error e = 0.3, 40 new seeds 1000–1039, 60 questions per stream. Run locally with 3 processes (`BENCH_PROCS=3`) because memory was short. Git commit `c7050bf`.

![](../docs/exp/bench.png)

**Result.** Late success (questions 41–60), mean ± 95% CI over 40 seeds:

| Variant | E7, seeds 0–39 | E17, seeds 1000–1039 |
|---|---|---|
| oracle | 1.000 | 1.000 |
| cosine | 0.958 ± 0.016 | 0.963 ± 0.022 |
| cosine + looped transformer, 1 pass | 0.955 ± 0.021 | 0.966 ± 0.016 |
| cosine + MLP Q (Memento credit) | 0.956 ± 0.017 | 0.960 ± 0.023 |
| cosine + looped transformer, 4 loops | 0.961 ± 0.021 | 0.949 ± 0.026 |
| MLP + replay | 0.876 ± 0.035 | 0.864 ± 0.038 |
| MLP + exploration | 0.770 ± 0.028 | 0.792 ± 0.039 |
| looped transformer alone | 0.412 ± 0.070 | 0.431 ± 0.074 |
| course rule | 0.302 ± 0.036 | 0.340 ± 0.034 |

**What it teaches.** The ranking holds, and every change is inside the intervals. E7's tiny lead for the 4-loop transformer (0.961 vs cosine's 0.958) was not real: on fresh seeds it is slightly behind (0.949 vs 0.963). The conclusion is now backed by a clean test: **no learned Q-network beats plain cosine**, and the course's credit rule stays far behind.

Files: `bench.py test`, [runs/20261218-0758-bench-test-fresh-seeds](runs/20261218-0758-bench-test-fresh-seeds/) (`table.txt`, `series.csv`). The run id uses the Mac's clock (PST); the cloud runs E15–E16 use UTC.

## E18 · adapter-v2-base (2026-12-18, local model in the cloud)

**Question.** The baseline for E19: the untrained 0.5B model on the v2 splits and test sets, same prompts, same GPU.

**How.** `adapter.py base` on Hugging Face Jobs `t4-small`, commit `c7050bf`. Greedy answer plus 8 samples at temperature 1 per question. The v2 splits are in the diagram under "How we test": train 0–5, validation 6–7, test 8–9, plus two test-only sets in `questions.py`:
- **changed rules**: the same 3 terms, but the feedback quotes different thresholds (Flight Risk 14 instead of 6, Rising Star 59 instead of 30, Stagnant Role 162 instead of 181). A model that memorised the old rules fails these;
- **new terms**: Burnout Risk (126), Loyal Veteran (328), Underpaid Senior (112), 4 questions each, never seen in training.

**Result.** Greedy right (pass@8 in brackets):

| Set | Rule shown in memory | No memory |
|---|---|---|
| train (18) | 0% (22%) | |
| validation (6) | 0% (33%) | |
| test (6) | 0% (0%) | 0% (0%) |
| test, changed rules (6) | 17% (17%) | |
| test, new terms (12) | 33% (42%) | |

It took 89 s.

**What it teaches.** Before training, the model rarely copies the rule from the feedback, and it never gets the 3 original terms right greedily. It does a little better on the new terms, whose rules are shorter.

Files: [runs/20261218-1601-adapter-v2-base](runs/20261218-1601-adapter-v2-base/) (`series.csv` has every greedy SQL).

## E19 · adapter-v2-grpo, seeds 1–3 (2026-12-18, local model in the cloud)

**Question.** E16 on clean splits. Does the adapter learn to **read the rule it is shown**, or did it memorise 3 rules? And is the result stable across random seeds?

**How.** `adapter.py train right 150 SEED` for seeds 1, 2 and 3 (`hf_job.py 150 1 2 3`), commit `959431e`:
- **Training:** the same GRPO loop as E16 (diagram under "Formal results"), 150 steps on the 18 training questions with memory = right. LoRA r 16, AdamW lr 1e-4, G = 8, temperature 1, no KL. The seed fixes the question order, the sampling and the LoRA initialisation.
- **Validation:** every 25 steps, greedy accuracy on the 6 validation questions. The checkpoint with the best validation score is kept (the earliest on ties). That choice is the only one made with data outside training.
- **Test:** after training, the kept checkpoint is evaluated once on every set: test with memory, test without memory, changed rules, new terms.
- **Time and cost:** 7.8–8.6 min of training per seed. The job ran 38 min in all (US$0.25 at $0.40/h). A first attempt (13.5 min, about US$0.09) trained seed 1 but crashed while saving its metrics, a bug in a dictionary key; `adapter.py check` now runs that code path.

**Result.**

| Seed | Kept step (validation greedy) | Steps that updated | Reward, first 10 → last 10 steps |
|---|---|---|---|
| 1 | 100 (6/6) | 12 of 150 | 0.16 → 1.00 |
| 2 | 50 (5/6) | 18 of 150 | 0.18 → 1.00 |
| 3 | 100 (6/6) | 17 of 150 | 0.44 → 1.00 |

Greedy accuracy on each set. Counts are pooled over the 3 seeds, with 95% Wilson intervals:

| Set | Before (E18) | After, seeds 1 / 2 / 3 | Pooled | 95% interval |
|---|---|---|---|---|
| train, rule shown | 0% | 100 / 100 / 100% | 54/54 | 93%–100% |
| validation, rule shown | 0% | 100 / 83 / 100% | 17/18 | 74%–99% |
| **test, rule shown** | 0% | 100 / 100 / 100% | **18/18** | 82%–100% |
| test, no memory | 0% | 0 / 0 / 0% | 0/18 | 0%–18% |
| **test, changed rule shown** | 17% | 100 / 100 / 100% | **18/18** | 82%–100% |
| **test, new term shown** | 33% | 100 / 92 / 100% | **35/36** | 86%–100% |

![](runs/20261218-1651-adapter-v2-grpo-seed3/test_sets.png)

![](runs/20261218-1639-adapter-v2-grpo-seed2/reward.png)

The only test miss: seed 2, Burnout Risk, wrote `WorkLifeBalance > 2` where the rule says `<= 2`.

**What it teaches.**
- **It reads the feedback; it did not memorise the rules.** With changed thresholds, a model that recalled the training rules would score 0. It scored 18/18. On terms it never trained on, 35/36. What GRPO taught is the skill "use the definition the evaluator's feedback gives", which is exactly what Memento's memory needs from a planner.
- **E16's conclusion survives the clean test**, now with 3 seeds instead of 1, and the "held-out" leak is gone.
- **Memory is still required.** Without it, 0/18 on test, on every seed. The adapter makes a small model a reliable reader of memory. It does not put the glossary into the weights.
- **Few updates do the work.** 12–18 of 150 steps changed the weights; the rest had all-equal rewards (Formal results, 3). Validation peaked by step 50–100, so 150 steps was more than enough.
- **Limits:** the test sets are small (6–36 questions), so each interval is wide (the lower ends are 82–86%). The changed rules keep the same columns. A rule on columns the model never saw in a memory case, or a rule much longer than these, is untested.

Files: `adapter.py`, `hf_job.py`, `plots.py` (`adapter_v2`), [seed 1](runs/20261218-1626-adapter-v2-grpo-seed1/), [seed 2](runs/20261218-1639-adapter-v2-grpo-seed2/), [seed 3](runs/20261218-1651-adapter-v2-grpo-seed3/). Each holds `series.csv` (every step), `val.csv` (validation curve), `eval.csv` (every greedy SQL per set) and `reward.png`. The LoRA weights are in `runs/_adapters/lora-v2-right-seed*` (git-ignored) and in the bucket.

## E20 · sampler-mismatch (2026-12-22, local model in the cloud)

**Question.** GRPO assumes the samples come from the model being trained. Did ours? In other words, did E16 and E19 already have an off-policy error?

**How.** For 64 sampled answers (8 training questions × 8), compare the probability the generator really used with the probability the training loss assumes. Same weights on both sides, so any gap comes from the sampler. `async_rl.py base` on an A10G.

**Result.**

| Sampler | Mean gap per answer, abs(log ratio) | Largest gap |
|---|---|---|
| What E16 and E19 used: `temperature=1.0` only | 0.97 | 1.87 |
| Plain sampling: also `top_p=1, top_k=0, repetition_penalty=1` | 0.00 | 0.00 |

**What it teaches.**
- **Yes, we had one, from the sampler and not from late weights.** `generate()` silently kept the model's own defaults (top_p 0.8, top_k 20, repetition penalty 1.05). A gap of 0.97 means the probability was off by a factor of about 2.6 per answer.
- **It did not change E19's conclusion.** E21 trains both ways: 72/72 test answers right with either sampler. The old sampler's training reward even rose faster, probably in part because that reward is measured on its own filtered, safer samples. Greedy scores of the untrained model are also the same with and without the defaults (5/36).
- **Weights were never late in E16 and E19:** one update per batch, on samples from the current weights.
- The Q-network with replay (E7, E17) learns from old records by design. We did not measure whether that is why it lost to plain cosine.

![](runs/20261222-1151-sampler-mismatch/mismatch.png)

Files: [runs/20261222-1151-sampler-mismatch](runs/20261222-1151-sampler-mismatch/).

## E21 · async-sql (2026-12-22, local model in the cloud)

**Question.** Async RL lets one GPU write samples while another trains, so samples arrive late, written by older weights. How late is too late, and does a correction help?

**How.** The E19 task and test sets, 0.5B model, 40 steps of 4 questions × 8 samples, LoRA r 16, AdamW lr 1e-4, seeds 1–3, one A10G. Every option starts from the same weights and sees the same questions. Lateness is simulated exactly: the batch trained at step $t$ is written with the weights of step $t - N$. The last step is scored; no checkpoint is picked.

![](../docs/exp/async.png)

The correction weights each answer $y_i$ and shrinks the step when few answers still count:

$$w_i = \min\left(\frac{\pi_{\text{now}}(y_i \mid x)}{\pi_{\text{gen}}(y_i \mid x)},\ 2\right), \qquad \text{ESS} = \frac{\left(\sum_{i=1}^{n} w_i\right)^2}{n\sum_{i=1}^{n} w_i^2}, \qquad \text{lr}_t = \text{lr}\cdot\text{ESS}$$

- $\pi_{\text{now}}$: the weights being trained; $\pi_{\text{gen}}$: the older weights that wrote the answer; $x$: the prompt;
- $w_i$: how much the answer still counts, capped at 2 so one answer can't dominate; it multiplies the advantage $A_i$;
- $n$: answers in the batch (32); ESS: the share of the batch that still counts (1 = all);
- the learning rate is scaled, not the gradient, because Adam divides the gradient's scale away.

**Result.** Test answers right with the rule in memory (original, changed and new rules; 24 questions × 3 seeds):

| Option | Right | Per seed (of 24) | Mean ESS |
|---|---|---|---|
| Fresh samples | 72/72 | 24, 24, 24 | 1.00 |
| Fresh, old sampler (E19's) | 72/72 | 24, 24, 24 | 0.94 |
| **2 steps late** | **72/72** | 24, 24, 24 | 0.77 |
| 8 steps late | 34/72 | 20, 14, 0 | 0.40 |
| 8 steps late, corrected | 48/72 | 24, 24, 0 | 0.71 |

For reference, on the same 24 questions the E19 adapter (150 steps) got 71/72 and the untrained model 5/24.

![](runs/20261222-1201-async-sql/curves.png)

**What it teaches.**
- **2 steps late is safe here, only slower to learn; 8 is not.** At 8 steps the model being trained no longer resembles the one that wrote the samples, and it is likely pushed by evidence that no longer applies until its SQL breaks.
- **The correction helps but is no guarantee:** 2 of 3 seeds recovered fully, one still collapsed to 0. Keeping samples fresh is the real fix. This agrees with [Song et al., 2026](https://arxiv.org/abs/2607.01083): the highest safe learning rate falls as samples get older.
- **ESS is the warning light.** It is cheap to compute at every step, and it averaged 0.40 at 8 steps late against 0.77 at 2.
- **Time and cost:** 73.9 min of A10G in 8 jobs at US$1.00/h, **about US$1.23**, including the two jobs that crashed.
- **Incident:** two of the first three jobs stopped when a collapsed model wrote an `AVG` over no rows and the verifier could not turn NaN into a count. `adapter.answer` now scores that as wrong, and only the lost options were re-run, with the same seeds.

Files: `async_rl.py`, `async_report.py` (raw files from the cloud go to `runs/_async/`, git-ignored), [runs/20261222-1201-async-sql](runs/20261222-1201-async-sql/).

---

## What we know now, and what we don't

| Known (measured) | Not known |
|---|---|
| The planner copies the shown rule (18/18) and never finds it alone (0/18, and 0/96 when sampled) | Whether the adapter handles longer rules or columns it never saw in a memory case |
| A GRPO harness adapter teaches a 0.5B model to use the rule its memory shows: on clean test sets, 18/18 with the original rules, 18/18 with changed rules and 35/36 on new terms, over 3 seeds; without memory it stays at 0/18 (E18–E19) | Whether a stronger hosted planner gains anything from an adapter (it is already 18/18 with memory) |
| Memento's 2 late real misses are retrieval errors (E12) | Whether feedback-in-the-embedding (E8) fixes them on the real stream |
| Lessons-in-prompt 27/30 > retrieval 25/30 > course rule 9/30; glossary in prompt 30/30 | Where notes stop fitting the prompt (how many terms) |
| Our evaluator named the right term 36/36 | The course's LLM-judge error rate |
| Cosine is within 0.012 of the oracle when the evaluator is right (simulated) | The best K; behaviour with many look-alike terms or hundreds of cases |
| Looped transformer, replay and exploration don't beat cosine at 60 questions, also on fresh test seeds (E17) | Whether a learned Q pays off after thousands of questions |
| The course's credit rule loses ~2 of 3 answers (simulated 0.30, real 0.30) | |
| GRPO tolerates samples 2 steps late and breaks at 8 (E21) | Where between 2 and 8 it breaks, and at other learning rates |

**Next experiments that would teach the most:**
1. ~~Log which cases were shown in `real_stream.py`~~: done in E12. They were retrieval errors.
2. Embed question + plan + feedback (E8) and re-run the real stream, to see if it removes the 2 retrieval misses.
3. ~~Re-run the GRPO adapter on a cloud GPU~~: done in E15–E16, then redone on clean splits with 3 seeds and the changed-glossary and new-term tests in E18–E19 (US$0.46 of cloud time in all on 2026-12-18).
4. Find where between 2 and 8 late steps the adapter breaks, and whether a lower learning rate moves that point.
5. Measure the course's LLM judge the way E5 measured Jev.
6. Add many look-alike glossary terms, so that similar stops meaning useful. That is the only setting where a learned ranking has room to win.

## How to add a run

To compare a new option with the old ones, score it on the same questions (or seeds) as the options it competes with, then add it to the matching decision in `compare.py` and re-run it. The Results tables in both READMEs update from the saved runs.

```python
from track import log_run
log_run("short-name", kind="sim" | "real" | "unit", question="What does this answer?",
        config={...}, metrics={...}, notes="what it means",
        series=dataframe, plots={"name.png": matplotlib_figure}, files={"table.txt": text})
```

Then add its section here: question, how, result, what it teaches, files.
