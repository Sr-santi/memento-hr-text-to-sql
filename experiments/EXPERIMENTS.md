# Experiments

Eight experiments, each with the same parts: introduction, method, reproduction, results, conclusion and data. The [definitions](README.md#definitions), the [question sets](README.md#question-sets) and the [common configuration](README.md#common-configuration) are in the README of this folder. The formulas are in [THEORY.md](THEORY.md).

1. [The test in the brief](#experiment-1-the-test-in-the-brief)
2. [Accuracy of the evaluator](#experiment-2-accuracy-of-the-evaluator)
3. [Content of the prompt](#experiment-3-content-of-the-prompt)
4. [Delivering the rules to the prompt](#experiment-4-delivering-the-rules-to-the-prompt)
5. [Selecting the cases](#experiment-5-selecting-the-cases)
6. [Text that represents a case](#experiment-6-text-that-represents-a-case)
7. [Training a harness adapter (LoRA)](#experiment-7-training-a-harness-adapter-lora)
8. [Training on samples from older weights](#experiment-8-training-on-samples-from-older-weights)

---

## Experiment 1. The test in the brief

**Introduction.** The brief asks the same question twice. The first answer should fail and the second should be correct, because the agent stored the first attempt and its feedback. The design follows [Memento](https://arxiv.org/abs/2508.16153), an agent that improves through a memory of past cases while its language model stays unchanged.

**Method.**

| Parameter | Value |
|:--|:--|
| Question | *¿Cuántos empleados son estrellas en ascenso?* (Rising Star, correct count 30) |
| Part A | empty memory, the question asked twice |
| Part B | memory with 2 Flight Risk and 2 Stagnant Role questions, then the question asked twice |
| Selection of cases | part A: cosine + Q-network, Memento update. Part B: also Q-network only, course update |
| Seed of the Q-network | 28 |

**Reproduction.** About US$0.005.

```sh
uv run jupyter nbconvert --to notebook --execute --inplace memento_hr.ipynb
```

**Results.**

| Part | Selection | First answer | Second answer |
|:--|:--|--:|--:|
| A | cosine + Q-network, Memento update | 144 | **30** |
| B | cosine + Q-network, Memento update | incorrect | **30** |
| B | Q-network only, course update | incorrect | 67 |

**Conclusion.** The agent passes the test, and the memory alone explains it: with 1 stored case and 2 places in the prompt, every case is shown and the Q-network has no effect ([proof](THEORY.md#2-selection-has-no-effect-with-few-cases)). In part B the course update ranked the only case with the correct rule 4th of 5, so the prompt did not contain it.

**Data.** [memento_hr.ipynb](../memento_hr.ipynb), [run](runs/20261215-1921-notebook-pdf-and-warm-bank/).

---

## Experiment 2. Accuracy of the evaluator

**Introduction.** The evaluator identifies the term of the question, and the code then compares the count with the correct one. If the term is wrong, the reward is wrong and the memory stores an incorrect rule. This experiment measures how often that happens.

**Method.**

| Parameter | Value |
|:--|:--|
| Model | Jev (`~typesafe/jev-latest`), a classification model, through OpenRouter |
| Questions | 30 about the three terms, and 6 about none of them |
| Metric | % of questions with the correct term, or "none" |

**Reproduction.** Less than US$0.001.

```sh
uv run python experiments/jev_accuracy.py
```

**Results.** 36 of 36 correct (95% interval 90–100%).

**Conclusion.** The rewards of the agent can be trusted on these questions. The evaluator proposed in the course, a language model that judges the plan, was not measured.

**Data.** [run](runs/20261217-1755-jev-accuracy/).

---

## Experiment 3. Content of the prompt

**Introduction.** The definitions of the terms are not in the data or in the instructions, so the planner can only obtain them from the cases in its prompt. This experiment fixes those cases by hand and measures the effect of each kind.

**Method.**

| Parameter | Value |
|:--|:--|
| Conditions | five, listed in the results; exact content in [PROMPTS.md](PROMPTS.md#content-of-cases-in-each-approach) |
| Questions | 18 per condition: paraphrases 0–5 of each term |
| Cases per prompt | 2 (0 in "No cases") |
| Additional test | no cases, 12 questions × 8 samples at temperature 1, to check whether the correct rule ever appears by chance |

**Reproduction.** About US$0.06 in total.

```sh
uv run python experiments/calibrate.py   # the five conditions
uv run python experiments/passk.py       # the additional test
```

**Results.**

<!-- table 3 -->
<img src="tables/experiment-3.png" alt="Table: results of Experiment 3" width="667">

<details><summary>Table as text</summary>

| Option | Correct | 95% interval | n | Verdict |
|:--|--:|:-:|--:|:--|
| **One case with the correct rule** | **100%** | **82–100%** | **18** | **best** |
| One correct and one incorrect rule | 94% | 74–99% | 18 | tied with best |
| No cases | 0% | 0–18% | 18 | below best |
| Cases about other terms | 0% | 0–18% | 18 | below best |
| Only an incorrect rule | 0% | 0–18% | 18 | below best |

</details>
<!-- /table 3 -->

Additional test: 0 of 96 samples correct.

**Conclusion.** The planner applies the rule it is shown, correct or not, and never finds the company definition by itself. The memory must therefore place one correct rule in the prompt. The second result also shows that reinforcement learning without cases cannot start: if no sample is correct, there is no signal to learn from ([proof](THEORY.md#4-a-group-with-equal-rewards-produces-no-update)).

**Data.** [conditions](runs/20261217-1754-planner-calibration/), [additional test](runs/20261218-0608-planner-pass-at-k/).

---

## Experiment 4. Delivering the rules to the prompt

**Introduction.** Experiment 3 chose the cases by hand. Here the agent works alone on a sequence of questions, and four approaches deliver the rules. Case memory is the approach of [Memento](https://arxiv.org/abs/2508.16153).

**Method.**

| Approach | Content of the prompt | Learns during the sequence |
|:--|:--|:--|
| All rules in the prompt | the three definitions | no |
| Accumulated rules | every rule the evaluator has quoted so far | yes |
| Case memory, Memento update | the 2 cases with the highest cosine + Q-network score | yes |
| Case memory, course update | the 2 cases with the highest Q-network score | yes |

| Parameter | Value |
|:--|:--|
| Sequence | 30 questions: random term and paraphrase, seed 0, same order for every approach |
| Start | empty memory, so the first question about each term cannot be answered (except with all the rules) |
| Q-network | MLP, Adam, learning rate 0.01, one update per question |

**Reproduction.** About US$0.05 and 10 minutes in total.

```sh
uv run python experiments/real_stream.py                          # the two updates
uv run python experiments/real_stream.py memento glossary notes   # the other approaches
```

**Results.**

<!-- table 4 -->
<img src="tables/experiment-4.png" alt="Table: results of Experiment 4" width="645">

<details><summary>Table as text</summary>

| Option | Correct | 95% interval | n | Verdict |
|:--|--:|:-:|--:|:--|
| **All rules in the prompt** | **100%** | **89–100%** | **30** | **best** |
| Accumulated rules | 90% | 74–97% | 30 | tied with best |
| Case memory, Memento update | 83% | 66–93% | 30 | below best |
| Case memory, course update | 30% | 17–48% | 30 | below best |

</details>
<!-- /table 4 -->

**Conclusion.** Writing all the rules in the prompt is best when they exist in writing and fit. Accumulated rules fail only on the first question about each term. Case memory fails on two more, because the two selected cases were about another term. The course update fails in most questions: it learns which cases were correct, not which cases help the current question.

**Limitation.** One sequence of 30 questions and three terms. With many terms the rules would no longer fit in the prompt, which is the situation case memory is designed for.

**Data.** [two updates](runs/20261217-1808-real-stream-30/), [other approaches](runs/20261218-0614-real-stream-approaches/).

---

## Experiment 5. Selecting the cases

**Introduction.** When the memory holds more than 2 cases, a method must select which ones to show. [Memento](https://arxiv.org/abs/2508.16153) trains a neural network for this, the Q-network. This experiment compares it with cosine similarity, which needs no training, and with three common extensions: replay of past data ([DQN](https://www.nature.com/articles/nature14236)), random exploration ([Gumbel top-k](https://arxiv.org/abs/1903.06059)) and a [looped transformer](https://arxiv.org/abs/2311.12424).

**Method.** A simulation, because each method needs thousands of questions. The embeddings are real. The planner is replaced by its success rate measured in Experiment 3: 1.00 with a correct rule, 0.94 with a correct and an incorrect rule, 0 otherwise.

![Simulation of one question: selection, planner, evaluator, memory and Q-network update](../docs/exp/bench.png)

| Method | Score of a case | Network trained on | Updates per question |
|:--|:--|:--|--:|
| Cosine similarity | cosine | – | 0 |
| Cosine + MLP | cosine + Q | the cases shown (Memento update) | 1 |
| Cosine + looped transformer | cosine + Q | the cases shown, with replay | 1 + 4 |
| Cosine + MLP, replay | cosine + Q | the cases shown, with replay | 1 + 4 |
| Cosine + MLP, replay, exploration | cosine + Q + random noise | the cases shown, with replay | 1 + 4 |
| Looped transformer only | Q | the cases shown, with replay | 1 + 4 |
| MLP only, course update | Q | the new case (course update) | 1 |
| Upper bound | knows which cases are correct | – | 0 |

| Parameter | Value |
|:--|:--|
| Sequence | 60 questions, random term and paraphrase; metric on questions 41–60 |
| Evaluator error rate | 30% of the rewards inverted, a demanding condition |
| MLP | 768 → 512 → 1, ReLU, 394,241 weights, Adam, learning rate 0.01 |
| Looped transformer | 1 block applied 4 times, size 64, 4 attention heads, 99,649 weights, Adam, learning rate 0.001 |
| Replay | 4 additional batches of 32 past records per question |
| Exploration | Gumbel noise, temperature 0.1 |
| Learning rates | chosen on seeds 0–19, among 3 values per network |
| Test | 40 seeds, 1000–1039, not used for any choice |

**Reproduction.** No cost; minutes on a laptop. `BENCH_PROCS=3` limits the memory used.

```sh
uv run python experiments/bench.py check   # verifies the simulation
uv run python experiments/bench.py sweep   # learning rates, seeds 0–19
uv run python experiments/bench.py test    # the results below, seeds 1000–1039
```

**Results.**

<!-- table 5 -->
<img src="tables/experiment-5.png" alt="Table: results of Experiment 5" width="725">

<details><summary>Table as text</summary>

| Option | Correct | 95% interval | Seeds | Verdict |
|:--|--:|:-:|--:|:--|
| Upper bound (knows the correct case) | 100.0% | 100.0–100.0% | 40 | upper bound |
| **Cosine similarity** | **96.2%** | **94.0–98.5%** | **40** | **best** |
| Cosine + MLP | 96.0% | 93.7–98.3% | 40 | tied with best |
| Cosine + looped transformer | 94.9% | 92.3–97.5% | 40 | tied with best |
| Cosine + MLP, replay | 86.4% | 82.6–90.1% | 40 | below best |
| Cosine + MLP, replay, exploration | 79.2% | 75.3–83.2% | 40 | below best |
| Looped transformer only | 43.1% | 35.7–50.5% | 40 | below best |
| MLP only, course update | 34.0% | 30.6–37.4% | 40 | below best |

</details>
<!-- /table 5 -->

The order is similar at lower evaluator error rates (`bench.py main`, seeds 0–39): with no errors, cosine reaches 98.8%, cosine + MLP 98.6% and the course update 33.2%.

**Conclusion.** Cosine similarity is the best choice: no network scored higher. The network receives the question and the plan of a case, but not its feedback, which is the only text that distinguishes a correct rule from an incorrect one. Replay and exploration reduce the result.

**Limitation.** Three terms and 60 questions. A trained selector may be useful with many similar terms or thousands of questions; neither was tested.

**Data.** [test](runs/20261218-0758-bench-test-fresh-seeds/), [learning rates](runs/20261217-1757-bench-lr-sweep/), [other error rates](runs/20261217-1801-bench-q-variants/).

---

## Experiment 6. Text that represents a case

**Introduction.** Cosine similarity compares the question with a text that represents each case. The agent uses the question and the plan. Experiment 5 suggests that the feedback is the missing information, so this experiment adds it.

**Method.** The simulation of Experiment 5 with cosine similarity.

| Parameter | Value |
|:--|:--|
| Texts compared | question + plan; question + plan + feedback |
| Evaluator error rate | 10% and 30% |
| Seeds | 40 (0–39), the same for both texts |

**Reproduction.** No cost; minutes on a laptop.

```sh
uv run python experiments/bench.py case_text
```

**Results.**

<!-- table 6 -->
<img src="tables/experiment-6.png" alt="Table: results of Experiment 6" width="627">

<details><summary>Table as text</summary>

| Option | Share | 95% interval | Seeds | Verdict |
|:--|--:|:-:|--:|:--|
| *Correct answers (higher is better), evaluator error rate 10%* |  |  |  |  |
| **Question + plan + feedback** | **99.9%** | **99.6–100.0%** | **40** | **best** |
| Question + plan | 98.5% | 97.7–99.3% | 40 | below best |
| *Correct answers (higher is better), evaluator error rate 30%* |  |  |  |  |
| **Question + plan + feedback** | **97.2%** | **94.7–99.8%** | **40** | **best** |
| Question + plan | 95.8% | 94.1–97.4% | 40 | tied with best |
| *Prompts with an incorrect rule (lower is better), evaluator error rate 10%* |  |  |  |  |
| **Question + plan + feedback** | **3.0%** | **0.8–5.2%** | **40** | **best** |
| Question + plan | 6.1% | 3.0–9.1% | 40 | below best |
| *Prompts with an incorrect rule (lower is better), evaluator error rate 30%* |  |  |  |  |
| **Question + plan + feedback** | **9.2%** | **5.7–12.8%** | **40** | **best** |
| Question + plan | 18.7% | 13.1–24.3% | 40 | below best |

</details>
<!-- /table 6 -->

**Conclusion.** Adding the feedback halves the prompts that contain an incorrect rule. The gain in correct answers is clear at an error rate of 10% and within the uncertainty at 30%. The agent of the notebook does not include this change; with an evaluator without errors (Experiment 2) it has little to correct.

**Data.** [run](runs/20261217-1804-bench-case-text/).

---

## Experiment 7. Training a harness adapter (LoRA)

**Introduction.** The previous experiments change the prompt. This one changes the model: it trains a **harness adapter** for Qwen2.5-Coder-0.5B, so that the model uses the rule contained in its prompt. The *harness* is the program around the model: it builds the prompt with the cases, runs the SQL and checks the count. A harness adapter is an adapter trained inside that program, with its reward. The method follows the [harness adapters](https://huggingface.co/blog/qwen4-harness-adapters) of Hugging Face at a smaller scale: a small set of additional weights ([LoRA](https://arxiv.org/abs/2106.09685)) trained by reinforcement learning ([GRPO](https://arxiv.org/abs/2402.03300)) while the original weights stay fixed.

**Architecture.** The harness adapter is not another agent or another step. It is a set of weights inside the model that writes the SQL.

<img src="../docs/exp/adapter.png" alt="Three diagrams. (a) The agent: prompt, planner, executor, check. (b) The small model with the adapter replaces the planner and the executor; the reward updates only the adapter. (c) In each linear layer the adapter adds the product of two small matrices to the output of the original matrix" width="820">

- **Position in the flow.** The small model replaces the planner and the executor: it reads the question and the 2 cases, and writes the SQL in one call. The check of the count is the same.
- **Inside the model.** In each linear layer the adapter adds a small correction to the output of the original matrix ([formula](THEORY.md#7-lora-adapter)). It has 8.8 million weights, 1.8% of the 494 million of the model.
- **Training and use.** During training the reward updates only the adapter. Afterwards the adapter stays fixed and the model answers without the reward.
- **Relation to the memory.** The memory supplies the rule and the adapter teaches the model to apply it. Here the 2 cases are chosen by hand, as in Experiment 3. The adapter was not connected to the memory of the agent, so the two loops have not been tested together.

**Method.** For each question the model generates 8 SQL queries. Correct ones receive reward 1 and the others 0. The update increases the probability of the queries above the group mean and decreases the rest ([formula](THEORY.md#3-grpo)). The prompt always contains 2 cases: one with the correct rule and one about another term.

![One GRPO step: question, model, 8 samples, reward, advantage, loss and update](../docs/exp/grpo.png)

| Parameter | Value |
|:--|:--|
| Model | `Qwen/Qwen2.5-Coder-0.5B-Instruct`, float32 |
| LoRA | rank 16, alpha 32, no dropout, all linear layers |
| Loss | GRPO without division by the standard deviation ([Dr. GRPO](https://arxiv.org/abs/2503.20783)), no KL term |
| Optimizer | AdamW, learning rate 1e-4 |
| Steps | 150; 1 question × 8 samples per step |
| Sampling | temperature 1, at most 96 tokens; the model's default top-p 0.8, top-k 20 and repetition penalty 1.05 also applied (effect measured in Experiment 8) |
| Checkpoint | the best on the validation questions, evaluated every 25 steps |
| Seeds | 1, 2, 3 |
| Hardware | Tesla T4 (Hugging Face Jobs, US$0.40 per hour) |

The questions are separated so that the test measures generalization:

![Question sets: 18 for training, 6 for validation, 6 for test, 6 with changed rules and 12 about new terms](../docs/exp/splits.png)

**Reproduction.** About 40 minutes and US$0.25. It requires a Hugging Face account with credit (`hf auth login`). Replace `<user>` with your user name.

```sh
uv run python experiments/adapter.py check   # verifies that no prompt quotes a question of another set
uvx --from huggingface_hub hf buckets create <user>/memento-hr-runs --private
uvx --from huggingface_hub hf jobs uv run --flavor t4-small --timeout 75m -e GIT_COMMIT=$(git rev-parse --short HEAD) \
    -v ./experiments:/code -v hf://buckets/<user>/memento-hr-runs:/out experiments/hf_job.py 150 1 2 3
uvx --from huggingface_hub hf buckets sync hf://buckets/<user>/memento-hr-runs /tmp/runs
uv run python experiments/hf_pull.py /tmp/runs
```

**Results.** Three seeds together.

<!-- table 7 -->
<img src="tables/experiment-7.png" alt="Table: results of Experiment 7" width="494">

<details><summary>Table as text</summary>

| Option | Correct | 95% interval | n | Verdict |
|:--|--:|:-:|--:|:--|
| *Test questions, rule in the prompt* |  |  |  |  |
| **Trained** | **100%** | **82–100%** | **6 × 3** | **best** |
| Untrained | 0% | 0–39% | 6 | below best |
| *Changed rules, rule in the prompt* |  |  |  |  |
| **Trained** | **100%** | **82–100%** | **6 × 3** | **best** |
| Untrained | 17% | 3–56% | 6 | below best |
| *New terms, rule in the prompt* |  |  |  |  |
| **Trained** | **97%** | **86–100%** | **12 × 3** | **best** |
| Untrained | 33% | 14–61% | 12 | below best |
| *Test questions, no cases* |  |  |  |  |
| Trained | 0% | 0–18% | 6 × 3 | same result |
| Untrained | 0% | 0–39% | 6 | same result |

</details>
<!-- /table 7 -->

![Percentage correct on the training and validation questions at each step](training.png)

The training curve is the share of correct samples, averaged over the last 10 steps. The validation curve is the accuracy on its 6 questions.

**Conclusion.** The model learned to read the rule in the prompt, not to memorize the three definitions: it is correct with changed rules and with terms absent from training. Without cases it remains at 0%, so the memory is still necessary. Only 12 to 18 of the 150 steps changed the weights, because the update is zero when the 8 samples receive the same reward.

**Limitation.** The test sets are small, 6 to 12 questions. The rules have a similar length and structure.

**Preliminary runs.** They are kept for traceability and do not support the conclusion.

- *Laptop (Apple M5).* One backward pass took 70 to 99 seconds. A later attempt left 14 MB of free memory and the computer restarted, most likely because of the training. `adapter.py` now refuses to start with less than 6 GB available, and the training moved to a cloud GPU. [Timing](runs/20261218-0630-adapter-trl-attempt/), [restart](runs/20261218-0654-adapter-grpo-right-crash/).
- *First cloud training.* It reached 12 of 12, but the training prompts quoted test questions inside the cases. The question sets above correct this. [Run](runs/20261218-1546-adapter-grpo-right/), at commit `d79d039`.

**Data.** [untrained](runs/20261218-1601-adapter-v2-base/), [seed 1](runs/20261218-1626-adapter-v2-grpo-seed1/), [seed 2](runs/20261218-1639-adapter-v2-grpo-seed2/), [seed 3](runs/20261218-1651-adapter-v2-grpo-seed3/).

---

## Experiment 8. Training on samples from older weights

**Introduction.** This experiment trains the same harness adapter in a different way. In Experiment 7 the model generates samples, stops, and updates its weights. Asynchronous training does both at once on different GPUs, which is faster, but the samples come from older weights. The **sample age** is the number of updates made since those weights. [AReaL](https://arxiv.org/abs/2505.24298) and [Stable Asynchrony](https://arxiv.org/abs/2602.17616) study this problem with larger models.

![Synchronous training and asynchronous training with sample age 2](../docs/exp/age.png)

**Method.** The model, LoRA, loss, learning rate and test sets of Experiment 7. The age is simulated on one GPU: the samples of step *t* are generated with the weights of step *t − age*.

| Parameter | Value |
|:--|:--|
| Sample age | 0, 2, 8, and 8 with correction |
| Correction | each sample is weighted by the ratio of its probabilities under the current and the older weights, at most 2, and the learning rate is multiplied by the effective sample size ([formula](THEORY.md#6-correction-for-older-samples)) |
| Steps | 40; 4 questions × 8 samples per step |
| Sampling | temperature 1, top-p 1, top-k disabled, repetition penalty 1. "Default sampler" repeats the sampling of Experiment 7 |
| Checkpoint | the last step |
| Seeds | 1, 2, 3 (1 and 2 for age 8; see below) |
| Metric | the 24 test questions with the rule in the prompt: 6 test, 6 changed rules, 12 new terms |
| Hardware | A10G (Hugging Face Jobs, US$1.00 per hour) |

**Reproduction.** About 75 minutes and US$1.25 in total. Run the second command for seeds 1, 2 and 3.

```sh
JOB="uvx --from huggingface_hub hf jobs uv run --flavor a10g-small --timeout 75m -v ./experiments:/code -v hf://buckets/<user>/memento-hr-runs:/out"
${=JOB} experiments/hf_job.py async base          # untrained model and sampler check
${=JOB} experiments/hf_job.py async sweep 1 40    # seed 1, 40 steps, every option
uvx --from huggingface_hub hf buckets sync hf://buckets/<user>/memento-hr-runs/async experiments/runs/_async
uv run python experiments/async_report.py
```

`${=JOB}` is zsh syntax; in bash write `$JOB`.

**Results.**

<!-- table 8 -->
<img src="tables/experiment-8.png" alt="Table: results of Experiment 8" width="621">

<details><summary>Table as text</summary>

| Option | Correct | 95% interval | n | Verdict |
|:--|--:|:-:|--:|:--|
| **Age 0** | **100%** | **95–100%** | **24 × 3** | **best** |
| Age 0, default sampler | 100% | 95–100% | 24 × 3 | tied with best |
| Age 2 | 100% | 95–100% | 24 × 3 | tied with best |
| Age 8, corrected | 100% | 93–100% | 24 × 2 | tied with best |
| Trained in Experiment 7 | 99% | 93–100% | 24 × 3 | tied with best |
| Age 8 | 71% | 57–82% | 24 × 2 | below best |
| Untrained | 21% | 9–40% | 24 × 1 | below best |

</details>
<!-- /table 8 -->

![Training reward, and difference between the current and the older weights, by sample age](runs/20261222-1201-async-sql/curves.png)

Mean of the seeds, averaged over the last 5 steps.

| Sample age | Correct per seed (of 24) | Mean effective sample size |
|:--|:--|--:|
| 0 | 24, 24, 24 | 1.00 |
| 2 | 24, 24, 24 | 0.77 |
| 8 | 20, 14 | 0.21 |
| 8, corrected | 24, 24 | 0.56 |

**Conclusion.** Age 2 does not reduce the result, although the reward increases more slowly. Age 8 does, and the correction restores it. Samples from the current weights remain the best choice, because no older sample scored higher.

| Reference | Finding | Here |
|:--|:--|:--|
| [AReaL](https://arxiv.org/abs/2505.24298), Table 2 | with a correction, little loss up to age 8; without it, at age 4, MATH500 falls from 89.5 to 66.9 | no loss at age 2 without correction; at age 8 the correction is necessary |
| [Stable Asynchrony](https://arxiv.org/abs/2602.17616), section 4.4 | limiting the sample weights is not enough at age 12; it also adapts the step size | both are applied, in a simpler form; age 12 was not tested |
| [Scaling Laws for Collapse](https://arxiv.org/abs/2607.01083), Table 1 | the highest stable learning rate is inversely proportional to the age | one learning rate tested |

**Limitation.** Two seeds at age 8, and one learning rate.

**Excluded seed.** Seed 3 at age 8, with and without correction, is excluded because its rewards are not valid. From step 7 of the uncorrected run every reward was 0, and correct queries were scored as incorrect. The probable cause is a generated query that modified the table; `DELETE` and `DROP` reproduce the effect. The scoring function now executes only one `SELECT` query, and `async_report.py` scores every stored answer again and excludes the runs that differ. The excluded data are in `void-eval.csv` and `void-series.csv`.

**Sampler check.** GRPO assumes that the samples follow the probabilities of the model. The default sampler of Experiment 7 changes them: the mean absolute difference in log-probability per sample is 0.97, against 0.00 with the sampling used here. The result is the same with both (100%). [Run](runs/20261222-1151-sampler-mismatch/).

**Data.** [run](runs/20261222-1201-async-sql/): `eval.csv` has every answer and `series.csv` every training step.
