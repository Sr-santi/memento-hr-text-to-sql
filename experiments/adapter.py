"""Harness adapter on our task: LoRA weights trained with GRPO inside our harness while the base model stays frozen.
Same recipe as huggingface.co/blog/qwen4-harness-adapters (2026-12-18): GRPO, LoRA, a pass/fail verifier,
Dr. GRPO loss (no std scaling), no KL. Scaled down to a 0.5B open model on a laptop (Apple M5, MPS).

The policy writes the SQL directly (planner and executor merged): it sees the schema, what memory shows, and the question.
The verifier runs the SQL on DuckDB: reward 1 if the count equals the glossary count, else 0.
Memory conditions (as in planner-calibration):  none = no cases | right = a same-term case whose feedback quotes the rule
+ one other-term success.  Train on paraphrases 0-5 of each term, evaluate on the unseen paraphrases 6-9.

    uv run python experiments/adapter.py base            # base model: greedy and pass@8, both conditions, all 30 questions
    uv run python experiments/adapter.py train right 40  # GRPO with memory in the prompt, then evaluate
    uv run python experiments/adapter.py train none 20   # GRPO at cold start (no memory), 20 steps, then evaluate
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from questions import QUESTIONS, WRONG_RULE
from track import log_run

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
GLOSSARY = {"Flight Risk": "PerformanceRating = 4 AND MonthlyIncome < 5000 AND TrainingTimesLastYear = 0",
            "Rising Star": "YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = 'No'",
            "Stagnant Role": "YearsInCurrentRole > 5 AND YearsSinceLastPromotion > 5"}
TERMS = list(QUESTIONS)
ROOT = Path(__file__).parent.parent
OUT = ROOT / "experiments" / "runs" / "_adapters"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
HARDWARE = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "Apple M5 (MPS)" if DEVICE == "mps" else "CPU"
MIN_FREE_GB, MPS_FRACTION = 6.0, 0.5


def guard():
    """2026-12-18 06:54 the Mac panicked mid-training: it tried to sleep with free memory at 14 MB, 8.6 GB wired by
    the GPU job, and the sleep transition timed out (run adapter-grpo-right-crash). So before any GPU work:
    1. re-run this script under `caffeinate -i`, which blocks idle sleep until the script exits;
    2. refuse to start with less than MIN_FREE_GB free + inactive memory (close Docker, other notebooks, old runs);
    3. cap PyTorch's GPU memory at MPS_FRACTION of what macOS recommends, so an overrun stops with an
       out-of-memory error instead of squeezing the whole machine."""
    if sys.platform != "darwin":  # cloud GPU (HF Jobs): no sleep or shared-memory risk
        return
    if not os.environ.get("ADAPTER_CAFFEINATED"):
        os.environ["ADAPTER_CAFFEINATED"] = "1"
        os.execvp("caffeinate", ["caffeinate", "-i", sys.executable, *sys.argv])
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", vm).group(1))
    pages = lambda k: int(re.search(rf"{k}:\s+(\d+)", vm).group(1))
    free_gb = (pages("Pages free") + pages("Pages inactive")) * page / 1e9
    if free_gb < MIN_FREE_GB:
        sys.exit(f"Only {free_gb:.1f} GB free; need {MIN_FREE_GB}. Close other apps or runs and retry.")
    if DEVICE == "mps":
        torch.mps.set_per_process_memory_fraction(MPS_FRACTION)
    print(f"guard ok: {free_gb:.1f} GB free, sleep blocked, GPU memory capped at {MPS_FRACTION:.0%}", flush=True)

con = duckdb.connect(":memory:")
con.execute(f"CREATE TABLE employees AS SELECT * FROM read_csv_auto('{ROOT / 'data' / 'hr_attrition.csv'}')")
SCHEMA = ", ".join(f"{c} {t}" for c, t in con.execute("SELECT column_name, column_type FROM (DESCRIBE employees)").fetchall())
TRUTH = {t: con.execute(f"SELECT COUNT(*) FROM employees WHERE {r}").fetchone()[0] for t, r in GLOSSARY.items()}
SYSTEM = f"""You write one DuckDB SQL query over the table employees({SCHEMA}).
Company jargon has exact definitions that you only know if a past case shows them.

Past cases, with the evaluator's feedback:
{{cases}}

If a past case's feedback gives a definition, use it exactly. Reply with the SQL only: no explanation, no code fences."""


def case_text(term, kind, i):
    q = QUESTIONS[term][6 + i % 4] if kind == "right" else QUESTIONS[term][i % 10]
    if kind == "right":  # a failed attempt whose feedback quotes the rule (what the notebook stores)
        return (f"[reward 0] Question: {q}\nPlan used:\n1. Count employees WHERE {WRONG_RULE[term]}\n"
                f"Evaluator feedback: Wrong result. HR glossary: {term} = {GLOSSARY[term]}")
    return (f"[reward 1] Question: {q}\nPlan used:\n1. Count employees WHERE {GLOSSARY[term]}\n"
            f"Evaluator feedback: Correct. HR glossary: {term} = {GLOSSARY[term]}")


def prompt(term, i, memory):
    other = [t for t in TERMS if t != term][i % 2]
    cases = "No past cases." if memory == "none" else case_text(term, "right", i) + "\n\n" + case_text(other, "ok", i)
    return [{"role": "system", "content": SYSTEM.format(cases=cases)}, {"role": "user", "content": QUESTIONS[term][i]}]


def answer(sql):
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql.strip())
    try:
        df = con.execute(sql).df()
    except Exception:
        return None
    if df.shape == (1, 1) and pd.api.types.is_number(df.iat[0, 0]):
        return int(df.iat[0, 0])
    return len(df)


def reward(completions, term, **_):  # TRL passes dataset columns as keyword lists
    return [float(answer(c[0]["content"]) == TRUTH[t]) for c, t in zip(completions, term)]


def evaluate(model, tok, memory, idx, k=8):
    """greedy success and pass@k (temperature 1) per question."""
    rows = []
    for t in TERMS:
        for i in idx:
            text = tok.apply_chat_template(prompt(t, i, memory), tokenize=False, add_generation_prompt=True)
            enc = tok([text] * (k + 1), return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                g = model.generate(**{k_: v[:1] for k_, v in enc.items()}, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
                s = model.generate(**{k_: v[1:] for k_, v in enc.items()}, max_new_tokens=160, do_sample=True, temperature=1.0, pad_token_id=tok.eos_token_id)
            n = enc["input_ids"].shape[1]
            outs = tok.batch_decode(g[:, n:], skip_special_tokens=True) + tok.batch_decode(s[:, n:], skip_special_tokens=True)
            ok = [answer(o) == TRUTH[t] for o in outs]
            rows.append({"term": t, "i": i, "memory": memory, "greedy": ok[0], "pass_at_k": any(ok[1:]),
                         "sample_rate": sum(ok[1:]) / k, "greedy_sql": outs[0][:300]})
    return pd.DataFrame(rows)


def load(adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16 if DEVICE == "cuda" else torch.bfloat16).to(DEVICE)  # T4 has no bf16
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).to(DEVICE)
    return model.eval(), tok


def summary(df):
    return df.groupby("memory")[["greedy", "pass_at_k", "sample_rate"]].mean().round(3)


def base():
    guard()
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = load()
    t0 = time.perf_counter()
    df = pd.concat([evaluate(model, tok, m, range(10)) for m in ("none", "right")])
    s = summary(df)
    print(s, f"\n{time.perf_counter() - t0:.0f}s")
    log_run("adapter-base-model", "real", f"Before training: how often does {MODEL} pass, with and without memory?",
            {"model": MODEL, "device": DEVICE, "hardware": HARDWARE, "k": 8, "questions": 30, "max_new_tokens": 160, "policy": "writes SQL directly"},
            {f"{m} {c}": s.loc[m, c] for m in s.index for c in s.columns} | {"seconds": round(time.perf_counter() - t0)},
            "pass@8 = 0 for a question means GRPO gets no advantage on it. The share with 0 < rate < 1 is what GRPO can learn from.",
            series=df)


def train(memory, steps=40, G=8, lr=1e-4):
    """Minimal on-policy GRPO (Dr. GRPO form): per step, one training question, G samples at temperature 1,
    advantage A_i = r_i - mean(r), one gradient step on -sum_i A_i * log p(y_i) / (G * max_tokens).
    With one update per batch of samples the PPO ratio is 1, so clipping never acts and is left out.
    ponytail: TRL's GRPOTrainer did not finish one step in 7 min on this laptop (MPS), see run adapter-trl-attempt."""
    import random
    guard()
    OUT.mkdir(parents=True, exist_ok=True)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = OUT / f"lora-{memory}"
    torch.manual_seed(28)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEVICE)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng, data, log, t0 = random.Random(28), [(t, i) for t in TERMS for i in range(6)], [], time.perf_counter()
    for step in range(1, steps + 1):
        t, i = rng.choice(data)
        enc = tok([tok.apply_chat_template(prompt(t, i, memory), tokenize=False, add_generation_prompt=True)] * G,
                  return_tensors="pt").to(DEVICE)
        n = enc["input_ids"].shape[1]
        model.eval()
        with torch.no_grad():
            seq = model.generate(**enc, max_new_tokens=96, do_sample=True, temperature=1.0, pad_token_id=tok.eos_token_id)
        comp = seq[:, n:]
        r = torch.tensor([float(answer(c) == TRUTH[t]) for c in tok.batch_decode(comp, skip_special_tokens=True)])
        adv = (r - r.mean()).to(DEVICE)
        loss = 0.0
        if adv.abs().sum() > 0:  # all pass or all fail: every advantage is 0, the update would be exactly zero
            model.train()
            is_eos = (comp == tok.eos_token_id).int()
            mask = ((is_eos.cumsum(1) - is_eos) == 0).float()  # tokens up to and including the first end token
            logits = model(seq, attention_mask=torch.ones_like(seq), logits_to_keep=comp.shape[1] + 1).logits[:, :-1].float()  # completion positions only: the 151k-word head is the memory hog
            logp = torch.log_softmax(logits, -1).gather(-1, comp[..., None]).squeeze(-1)
            l = -(adv[:, None] * logp * mask).sum() / (G * 96)
            opt.zero_grad(); l.backward(); opt.step()
            loss = l.item()
        log.append({"step": step, "term": t, "i": i, "reward": r.mean().item(), "updated": bool(adv.abs().sum() > 0),
                    "loss": loss, "seconds": time.perf_counter() - t0})
        print(log[-1], flush=True)
        pd.DataFrame(log).to_csv(OUT / f"progress-{memory}.csv", index=False)  # survives a crash
    secs = time.perf_counter() - t0
    model.save_pretrained(out)
    log = pd.DataFrame(log)
    model.eval()
    ev = pd.concat([evaluate(model, tok, m, range(6, 10)).assign(split="held-out") for m in ("none", "right")]
                   + [evaluate(model, tok, m, range(6)).assign(split="train") for m in ("none", "right")])
    s = ev.groupby(["split", "memory"])[["greedy", "pass_at_k", "sample_rate"]].mean().round(3)
    print(s)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(log.step, log.reward, "o", ms=3, color="#d6127e", alpha=.5, label="per step")
    ax.plot(log.step, log.reward.rolling(10, min_periods=1).mean(), color="#0d1c24", label="rolling 10")
    ax.set_ylim(-0.05, 1.05); ax.set_xlabel("GRPO step (1 question x 8 samples)"); ax.set_ylabel("share of samples right")
    ax.set_title(f"Harness adapter training, memory = {memory}"); ax.legend()
    log_run(f"adapter-grpo-{memory}", "real", f"Harness adapter: does GRPO + LoRA on {MODEL} learn the task (memory = {memory})?",
            {"model": MODEL, "device": DEVICE, "hardware": HARDWARE, "train_questions": "paraphrases 0-5 per term (18)", "eval": "held-out 6-9 (12) and train (18)",
             "memory_in_training": memory, "steps": steps, "group": G, "lr": lr, "optimizer": "AdamW",
             "lora": "r 16, alpha 32, all linear", "loss": "Dr. GRPO, on-policy, 1 update per group, no KL",
             "max_new_tokens": 96, "temperature": 1.0, "dtype": "float32"},
            {f"{sp}/{m} {c}": s.loc[(sp, m), c] for sp, m in s.index for c in s.columns}
            | {"train_minutes": round(secs / 60, 1), "steps_with_signal": int(log.updated.sum()),
               "reward_first10": round(log.reward.head(10).mean(), 3), "reward_last10": round(log.reward.tail(10).mean(), 3)},
            "Base model before training: run adapter-base-model. LoRA weights in runs/_adapters (git-ignored).",
            series=log, plots={"reward.png": fig}, files={"eval.csv": ev.to_csv(index=False)})


if __name__ == "__main__":
    {"base": base, "train": lambda: train(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40)}[sys.argv[1]]()
