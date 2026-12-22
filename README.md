# An agent that learns to answer HR questions

You ask a question in Spanish, like *¿Cuántos empleados son estrellas en ascenso?* (how many rising stars?). The agent writes SQL, runs it on a table of 1,470 employees and returns a count. This project compares ways for the agent to learn from its errors.

*Reto V, NLP Avanzado (BBVA).*

**Summary.** The answers depend on company rules that are not in the data. With the correct rule in the prompt, the model goes from 0% to 100% of correct answers. Selecting past cases with a trained network is no better than text similarity. Training a harness adapter (a small set of additional weights) for a small model raises it from 21% to 99%.

## Method

<img src="docs/how-it-learns.png" alt="A question goes through three steps: find similar cases, the model writes SQL, check the count. The check feeds two loops: memory, which improves the prompt, and training, which improves the model" width="820">

The agent compares each answer with the correct count. The result feeds two learning loops, studied separately:

- **Loop 1, memory.** The attempt and its feedback are stored and shown in later prompts. The model does not change. Model: Gemini 3.1 Flash Lite.
- **Loop 2, training.** Correct answers are rewarded, and the reward updates a [**harness adapter**](https://huggingface.co/blog/qwen4-harness-adapters): additional weights (LoRA) inside the model, trained within the program that builds the prompt, runs the SQL and checks the count. The original weights do not change. Model: Qwen 0.5B, small enough to train. It replaces the two calls to Gemini ([architecture](#training-of-the-harness-adapter-experiment-7-experiment-8)).

The two loops have not been tested together: in Loop 2 the cases in the prompt are chosen by hand.

**Prompt.** The planner receives this prompt. The approaches differ in the content of `{cases}`:

```text
You are the planner of a text-to-SQL agent over one DuckDB table: employees({schema}).
Company jargon has exact definitions that you only know if a past case shows them.

Past cases, with the evaluator's feedback:
{cases}

Write a short numbered plan for the SQL executor. […]
If a past case's feedback gives a definition, use it exactly.
```

A second prompt converts the plan into SQL. All the prompts are in [PROMPTS.md](experiments/PROMPTS.md).

**Example.** The test in the brief asks the question twice ([Experiment 1](experiments/EXPERIMENTS.md#experiment-1-the-test-in-the-brief)):

| | First attempt, empty memory | Second attempt, one case in memory |
|:--|:--|:--|
| **Filter in the SQL** | `PerformanceRating = 4 AND YearsSinceLastPromotion <= 1` | `YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = FALSE` |
| **Count** | 144 | 30 |
| **Feedback** | Wrong result (144). HR glossary: Rising Star = YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = 'No' | Correct. |

In the first attempt the model invents a rule. The feedback is stored, and in the second attempt the model applies the correct rule.

## Results

<!-- results -->
| # | Question | Result | In the literature |
|:-:|:--|:--|:--|
| [1](experiments/EXPERIMENTS.md#experiment-1-the-test-in-the-brief) | Does the agent pass the test in the brief? | First attempt 144 (incorrect), second attempt 30 (correct) | – |
| [2](experiments/EXPERIMENTS.md#experiment-2-accuracy-of-the-evaluator) | Does the evaluator identify the correct term? | 36 of 36 questions | – |
| [3](experiments/EXPERIMENTS.md#experiment-3-content-of-the-prompt) | What must the prompt contain? | The correct rule: 100%. Without it: 0% | – |
| [4](experiments/EXPERIMENTS.md#experiment-4-delivering-the-rules-to-the-prompt) | How should the rules reach the prompt? | All rules in the prompt 100%; case memory 83% | [Memento](https://arxiv.org/abs/2508.16153): case memory adds 4.7 to 9.6 points |
| [5](experiments/EXPERIMENTS.md#experiment-5-selecting-the-cases) | Which method should select the cases? | Cosine similarity 96%; best Q-network 96% | [Memento](https://arxiv.org/abs/2508.16153): a learned selector adds 0.6 to 1.0 points |
| [6](experiments/EXPERIMENTS.md#experiment-6-text-that-represents-a-case) | Which text should represent a case? | With the feedback included, prompts with an incorrect rule fall from 19% to 9% | – |
| [7](experiments/EXPERIMENTS.md#experiment-7-training-a-harness-adapter-lora) | Does a harness adapter improve a small model? | From 21% to 99% | – |
| [8](experiments/EXPERIMENTS.md#experiment-8-training-on-samples-from-older-weights) | Can training use samples from older weights? | Age 2: 100%. Age 8: 71%, or 100% with a correction | [AReaL](https://arxiv.org/abs/2505.24298): little loss up to age 8, with a correction |

Each number links to the experiment: its method, hyperparameters, commands and full results. *Points* are percentage points: from 21% to 100% is +79 points.

### Comparison of all approaches

Every approach is scored on one metric, the **percentage of questions answered correctly**. Each group has a **reference**, its starting point. The best approach of each group is highlighted; when several tie, the simplest one is.

![Bar chart with 95% intervals: percentage of correct answers of every approach in three groups](experiments/results.png)

<img src="experiments/tables/approaches.png" alt="Table: every approach, its share of correct answers and the difference from the reference; the best of each group is highlighted" width="790">

<details><summary>Table as text</summary>

| Approach | Correct | Difference | Evaluated on | Experiment |
|:--|--:|--:|:--|:-:|
| *Content of the prompt* |  |  |  |  |
| No cases | 0% | reference | 18 questions | [3](experiments/EXPERIMENTS.md#experiment-3-content-of-the-prompt) |
| **All rules in the prompt** | **100%** | **+100** | **30 questions** | **[4](experiments/EXPERIMENTS.md#experiment-4-delivering-the-rules-to-the-prompt)** |
| One case with the correct rule | 100% | +100 | 18 questions | [3](experiments/EXPERIMENTS.md#experiment-3-content-of-the-prompt) |
| One correct and one incorrect rule | 94% | +94 | 18 questions | [3](experiments/EXPERIMENTS.md#experiment-3-content-of-the-prompt) |
| Accumulated rules | 90% | +90 | 30 questions | [4](experiments/EXPERIMENTS.md#experiment-4-delivering-the-rules-to-the-prompt) |
| Case memory, Memento update | 83% | +83 | 30 questions | [4](experiments/EXPERIMENTS.md#experiment-4-delivering-the-rules-to-the-prompt) |
| Case memory, course update | 30% | +30 | 30 questions | [4](experiments/EXPERIMENTS.md#experiment-4-delivering-the-rules-to-the-prompt) |
| Cases about other terms | 0% | 0 | 18 questions | [3](experiments/EXPERIMENTS.md#experiment-3-content-of-the-prompt) |
| Only an incorrect rule | 0% | 0 | 18 questions | [3](experiments/EXPERIMENTS.md#experiment-3-content-of-the-prompt) |
| *Selection of the cases (simulation)* |  |  |  |  |
| **Cosine similarity** | **96%** | **reference** | **40 seeds** | **[5](experiments/EXPERIMENTS.md#experiment-5-selecting-the-cases)** |
| Cosine + MLP | 96% | 0 | 40 seeds | [5](experiments/EXPERIMENTS.md#experiment-5-selecting-the-cases) |
| Cosine + looped transformer | 95% | −1 | 40 seeds | [5](experiments/EXPERIMENTS.md#experiment-5-selecting-the-cases) |
| Cosine + MLP, replay | 86% | −10 | 40 seeds | [5](experiments/EXPERIMENTS.md#experiment-5-selecting-the-cases) |
| Cosine + MLP, replay, exploration | 79% | −17 | 40 seeds | [5](experiments/EXPERIMENTS.md#experiment-5-selecting-the-cases) |
| Looped transformer only | 43% | −53 | 40 seeds | [5](experiments/EXPERIMENTS.md#experiment-5-selecting-the-cases) |
| MLP only, course update | 34% | −62 | 40 seeds | [5](experiments/EXPERIMENTS.md#experiment-5-selecting-the-cases) |
| *Training of the harness adapter (GRPO)* |  |  |  |  |
| Untrained | 21% | reference | 24 questions | [8](experiments/EXPERIMENTS.md#experiment-8-training-on-samples-from-older-weights) |
| **Sample age 0** | **100%** | **+79** | **24 questions × 3 seeds** | **[8](experiments/EXPERIMENTS.md#experiment-8-training-on-samples-from-older-weights)** |
| Sample age 2 | 100% | +79 | 24 questions × 3 seeds | [8](experiments/EXPERIMENTS.md#experiment-8-training-on-samples-from-older-weights) |
| Sample age 8, corrected | 100% | +79 | 24 questions × 2 seeds | [8](experiments/EXPERIMENTS.md#experiment-8-training-on-samples-from-older-weights) |
| Sample age 0, 150 steps | 99% | +78 | 24 questions × 3 seeds | [7](experiments/EXPERIMENTS.md#experiment-7-training-a-harness-adapter-lora) |
| Sample age 8 | 71% | +50 | 24 questions × 2 seeds | [8](experiments/EXPERIMENTS.md#experiment-8-training-on-samples-from-older-weights) |

</details>

Compare approaches inside a group only, because each group uses its own questions.

### Content of the prompt ([Experiment 3](experiments/EXPERIMENTS.md#experiment-3-content-of-the-prompt), [Experiment 4](experiments/EXPERIMENTS.md#experiment-4-delivering-the-rules-to-the-prompt))

The model answers correctly only when the prompt contains the correct rule: 100% with it, 0% without it. It also copies an incorrect rule.

**Best:** write all the rules in the prompt (100%). This requires that the rules are already written down and fit in the prompt. If they are not written down, accumulating the rules quoted by the evaluator reaches 90%, and case memory 83%.

### Selection of the cases ([Experiment 5](experiments/EXPERIMENTS.md#experiment-5-selecting-the-cases), [Experiment 6](experiments/EXPERIMENTS.md#experiment-6-text-that-represents-a-case))

When the memory holds more cases than the prompt shows, a method must select them. We compared the similarity of the texts with neural networks trained to predict which case helps (Q-networks).

**Best:** cosine similarity (96%), which needs no training. No Q-network scored higher. [Memento](https://arxiv.org/abs/2508.16153) also reports a small gain from learning, 0.6 to 1.0 points.

### Training of the harness adapter ([Experiment 7](experiments/EXPERIMENTS.md#experiment-7-training-a-harness-adapter-lora), [Experiment 8](experiments/EXPERIMENTS.md#experiment-8-training-on-samples-from-older-weights))

The [harness adapter](https://huggingface.co/blog/qwen4-harness-adapters) is a set of additional weights inside Qwen 0.5B, the model that writes the SQL. It is trained inside the *harness*, the program that builds the prompt, runs the SQL and checks the count. This model replaces the planner and the executor:

<img src="docs/exp/adapter.png" alt="(a) The agent: prompt, planner, executor, check. (b) The small model with the adapter replaces the planner and the executor; the reward updates only the adapter. (c) In each linear layer the adapter adds the product of two small matrices to the output of the original matrix" width="820">

Before training the model is correct in 21% of the questions: in 16 of its 19 errors it copies the incorrect plan of the case instead of the rule in the feedback. We trained the adapter with reinforcement learning (GRPO), rewarding correct answers. With it, the model reached 99%, including rules and terms absent from training.

Training is faster when one GPU generates samples while another updates the weights (asynchronous training). The samples then come from older weights. Their **age** is the number of updates made since those weights.

<img src="docs/exp/age.png" alt="Synchronous training: each version learns from its own samples. Asynchronous training: version 3 learns from samples of version 1, so the sample age is 2" width="760">

**Best:** samples from the current weights, age 0 (100%). Age 2 loses nothing (100%). Age 8 falls to 71%, and a correction that reduces the weight of outdated samples restores 100% (2 seeds only).

One test question, *¿Cuántos empleados entran en la categoría estrella en ascenso?*, answered by each model:

| Model | Filter in its SQL | Correct |
|:--|:--|:-:|
| Untrained | `PerformanceRating = 4 AND YearsSinceLastPromotion <= 1` | no |
| Trained, age 0 | `YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = 'No'` | yes |
| Trained, age 8 | `YearsAtCompany <= 2 AND JobInvolvement = 'Star'` | no |
| Trained, age 8, corrected | `YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = 'No'` | yes |

The literature shows the same pattern, with larger models and other tasks. [AReaL](https://arxiv.org/abs/2505.24298) trains well up to age 8 with a correction; without it, at age 4, its MATH500 score falls from 89.5 to 66.9. [Stable Asynchrony](https://arxiv.org/abs/2602.17616) reports that limiting the weight of each sample is not enough at age 12. [Scaling Laws for Collapse](https://arxiv.org/abs/2607.01083) finds that the highest stable learning rate is inversely proportional to the age.
<!-- /results -->

## Limitations

- **Small samples:** 18 to 30 questions in Experiments 3 and 4, 24 test questions in Experiments 7 and 8. The intervals in the figure show the uncertainty.
- **Few terms:** three for the agent, six for the small model. A larger glossary was not tested.
- **Simulation:** Experiments 5 and 6 replace the planner by its measured success rate.
- **Two seeds at age 8:** the third is excluded because its rewards were not valid ([Experiment 8](experiments/EXPERIMENTS.md#experiment-8-training-on-samples-from-older-weights)).

## Reproduction

```sh
cp .env.example .env   # write your OpenRouter key in OPENROUTER_API_KEY
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace memento_hr.ipynb   # the agent, about US$0.005
```

The commands, cost and hyperparameters of each experiment are in [EXPERIMENTS.md](experiments/EXPERIMENTS.md). All the experiments together cost US$1.82.

## Repository

| File | Content |
|:--|:--|
| [memento_hr.ipynb](memento_hr.ipynb) | the agent and the test in the brief |
| [experiments/README.md](experiments/README.md) | guide: definitions, configuration, question sets, metric, reproduction, cost |
| [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md) | the eight experiments |
| [experiments/PROMPTS.md](experiments/PROMPTS.md) | the prompts |
| [experiments/THEORY.md](experiments/THEORY.md) | formulas and proofs |
| [docs/index.html](docs/index.html) | introduction to the theory |

## References

**Brief**

1. *Reto V: NLP (BBVA)*, NLP Avanzado course brief (PDF, not in this repo).

**Agent and learning**

2. Zhou et al., 2025. [Memento: Fine-tuning LLM Agents without Fine-tuning LLMs](https://arxiv.org/abs/2508.16153). The case bank + Q-network retriever this project follows.
3. Kingma & Ba, 2014. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). The Q-network's optimizer.
4. Mnih et al., 2015. [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236) (DQN). Experience replay.
5. Kool et al., 2019. [The Gumbel-Top-k Trick for Sampling Sequences Without Replacement](https://arxiv.org/abs/1903.06059). Exploration when picking cases.
6. Giannou et al., 2023. [Looped Transformers as Programmable Computers](https://arxiv.org/abs/2301.13196). Looped Q-network.
7. Yang et al., 2023. [Looped Transformers are Better at Learning Learning Algorithms](https://arxiv.org/abs/2311.12424). Looped Q-network.

**Harness adapter**

8. Hugging Face, 2026-12-18. [Harness adapters](https://huggingface.co/blog/qwen4-harness-adapters). The recipe the adapter runs follow.
9. Hu et al., 2021. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
10. Shao et al., 2024. [DeepSeekMath](https://arxiv.org/abs/2402.03300). Introduces GRPO.
11. Liu et al., 2025. [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783). Dr. GRPO, the loss used here.

**Async training**

12. AE Studio on Modal, 2026. [Building an RL theorem-proving workflow on Modal](https://modal.com/blog/building-an-rl-theorem-proving-workflow-on-modal). A synchronous GRPO loop with CPU verifiers.
13. Fu et al., 2025. [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298). Effect of the sample age.
14. NVIDIA. [NeMo RL: async GRPO](https://docs.nvidia.com/nemo/rl/latest/guides/async-grpo.html). Importance weights and the maximum sample age.
15. Hugging Face, 2026. [Keep the tokens flowing](https://huggingface.co/blog/async-rl-training-landscape). Survey of async RL libraries.
16. Song et al., 2026. [Scaling Laws for Collapse in Asynchronous GRPO](https://arxiv.org/abs/2607.01083).
17. Huang et al., 2026. [Stable Asynchrony](https://arxiv.org/abs/2602.17616). Step size scaled by the effective sample size.

**Statistics**

18. Wilson, 1927. Probable inference, the law of succession, and statistical inference. *JASA* 22: 209–212. The 95% interval for % right.
19. Hanley & Lippman-Hand, 1983. If nothing goes wrong, is everything all right? *JAMA* 249: 1743–1745. The rule of three.
20. Efron, 1979. Bootstrap methods: another look at the jackknife. *Annals of Statistics* 7: 1–26. The paired bootstrap behind "tied" / "below".

**Models, data and tools**

21. LLM: `google/gemini-3.1-flash-lite` via [OpenRouter](https://openrouter.ai).
22. Embeddings: [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).
23. Small model: [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct).
24. HR data: the CSV from the [female_male_salary_dep](https://huggingface.co/spaces/Zhibekaa/female_male_salary_dep) Hugging Face Space, loaded by the notebook.
25. [DuckDB](https://duckdb.org), [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs), [D2](https://d2lang.com), [Lean 4](https://lean-lang.org).
