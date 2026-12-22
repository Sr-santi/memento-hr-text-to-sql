"""Harness adapter on our task: LoRA weights trained with GRPO inside our harness while the base model stays frozen.
Same recipe as huggingface.co/blog/qwen4-harness-adapters (2026-12-18): GRPO, LoRA, a pass/fail verifier,
Dr. GRPO loss (no std scaling), no KL. Scaled down to a 0.5B open model on a laptop (Apple M5, MPS).

The policy writes the SQL directly (planner and executor merged): it sees the schema, what memory shows, and the question.
The verifier runs the SQL on DuckDB: reward 1 if the count equals the glossary count, else 0.
Memory conditions (as in planner-calibration):  none = no cases | right = a same-term case whose feedback quotes the rule
+ one other-term success.
Splits (v2): train = paraphrases 0-5 per term, validation = 6-7 (picks the checkpoint), test = 8-9, plus two test-only
sets: the same terms with changed thresholds, and 3 new terms (questions.py). Each prompt only quotes text from its split.

    uv run python experiments/adapter.py base                # base model on every split and test set, greedy + pass@8
    uv run python experiments/adapter.py train right 150 1   # GRPO with memory, 150 steps, seed 1; then test once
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
from questions import CHANGED_RULE, NEW_TERMS, QUESTIONS, WRONG_RULE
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
SYSTEM = f"""You write one DuckDB SQL query over the table employees({SCHEMA}).
Company jargon has exact definitions that you only know if a past case shows them.

Past cases, with the evaluator's feedback:
{{cases}}

If a past case's feedback gives a definition, use it exactly. Reply with the SQL only: no explanation, no code fences."""


# Splits over the 10 paraphrases per term (v2). The preliminary run (commit d79d039) trained on 0-5 and tested on 6-9, but its memory cases
# quoted paraphrases 6-9 during training, so that test was not clean. Now every prompt only uses text from its own split.
SPLIT = {"train": range(0, 6), "val": range(6, 8), "test": range(8, 10)}


def case_text(term, q, rule, wrong=None):
    if wrong:  # a failed attempt whose feedback quotes the rule (what the notebook stores)
        return (f"[reward 0] Question: {q}\nPlan used:\n1. Count employees WHERE {wrong}\n"
                f"Evaluator feedback: Wrong result. HR glossary: {term} = {rule}")
    return (f"[reward 1] Question: {q}\nPlan used:\n1. Count employees WHERE {rule}\n"
            f"Evaluator feedback: Correct. HR glossary: {term} = {rule}")


def items(split, kind="orig"):
    """One dict per question: the question, the rule that decides the reward, and the two memory cases' text.
    orig = glossary rules | changed = same terms, test-only thresholds | new = test-only terms."""
    out = []
    if kind == "new":
        for t, (rule, wrong, qs) in NEW_TERMS.items():
            for j, q in enumerate(qs):
                other = TERMS[j % 3]
                out.append(dict(term=t, q=q, rule=rule, wrong=wrong, case_q=qs[(j + 1) % len(qs)],
                                other=other, other_q=QUESTIONS[other][SPLIT["test"][j % 2]]))
        return out
    pool = list(SPLIT[split])
    for t in TERMS:
        for n, i in enumerate(pool):
            other = [x for x in TERMS if x != t][i % 2]
            out.append(dict(term=t, q=QUESTIONS[t][i], rule=(CHANGED_RULE if kind == "changed" else GLOSSARY)[t],
                            wrong=WRONG_RULE[t], case_q=QUESTIONS[t][pool[(n + 1) % len(pool)]],
                            other=other, other_q=QUESTIONS[other][i]))
    return out


def prompt(it, memory):
    cases = ("No past cases." if memory == "none" else case_text(it["term"], it["case_q"], it["rule"], it["wrong"])
             + "\n\n" + case_text(it["other"], it["other_q"], GLOSSARY[it["other"]]))
    return [{"role": "system", "content": SYSTEM.format(cases=cases)}, {"role": "user", "content": it["q"]}]


_truth = {}
def truth(rule):
    if rule not in _truth:
        _truth[rule] = con.execute(f"SELECT COUNT(*) FROM employees WHERE {rule}").fetchone()[0]
    return _truth[rule]


def answer(sql):
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql.strip())
    try:
        kinds = [s.type for s in duckdb.extract_statements(sql)]
        if kinds != [duckdb.StatementType.SELECT]:  # model SQL must never change the table: a DELETE or DROP makes every later score wrong
            return None
        df = con.execute(sql).df()
    except (duckdb.FatalException, duckdb.InternalException):
        raise  # the database is broken, so every later score would be wrong too
    except Exception:
        return None
    if df.shape == (1, 1) and pd.api.types.is_number(df.iat[0, 0]):
        return int(df.iat[0, 0]) if pd.notna(df.iat[0, 0]) and abs(df.iat[0, 0]) != float("inf") else None  # SUM or AVG over no rows is NaN
    return len(df)


def evaluate(model, tok, memory, its, k=8):
    """greedy success and pass@k (temperature 1) per question; k=0 for greedy only."""
    rows = []
    for it in its:
        text = tok.apply_chat_template(prompt(it, memory), tokenize=False, add_generation_prompt=True)
        enc = tok([text] * (k + 1), return_tensors="pt").to(DEVICE)
        n = enc["input_ids"].shape[1]
        with torch.no_grad():
            g = model.generate(**{k_: v[:1] for k_, v in enc.items()}, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            outs = tok.batch_decode(g[:, n:], skip_special_tokens=True)
            if k:
                s = model.generate(**{k_: v[1:] for k_, v in enc.items()}, max_new_tokens=160, do_sample=True, temperature=1.0, pad_token_id=tok.eos_token_id)
                outs += tok.batch_decode(s[:, n:], skip_special_tokens=True)
        ok = [answer(o) == truth(it["rule"]) for o in outs]
        rows.append({"term": it["term"], "question": it["q"], "memory": memory, "greedy": ok[0],
                     "pass_at_k": any(ok[1:]) if k else None, "sample_rate": sum(ok[1:]) / k if k else None,
                     "greedy_sql": outs[0][:300]})
    return pd.DataFrame(rows)


TEST_SETS = [("train", "orig", "right"), ("val", "orig", "right"), ("test", "orig", "right"), ("test", "orig", "none"),
             ("test", "changed", "right"), ("test", "new", "right")]


def evaluate_all(model, tok):
    return pd.concat([evaluate(model, tok, mem, items(sp, kind)).assign(split=sp, rules=kind)
                      for sp, kind, mem in TEST_SETS])


def table(ev):
    return ev.groupby(["split", "rules", "memory"], sort=False)[["greedy", "pass_at_k", "sample_rate"]].mean().round(3)


def metrics_of(s):
    return {f"{sp}/{kd}/{m} {c}": s.loc[(sp, kd, m), c] for sp, kd, m in s.index for c in s.columns}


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
    ev = evaluate_all(model, tok)
    s = table(ev)
    print(s, f"\n{time.perf_counter() - t0:.0f}s")
    log_run("adapter-v2-base", "real", f"Before training, on the v2 splits: how often does {MODEL} pass?",
            {"model": MODEL, "device": DEVICE, "hardware": HARDWARE, "k": 8, "max_new_tokens": 160, "splits": {k: list(v) for k, v in SPLIT.items()},
             "test_sets": TEST_SETS},
            metrics_of(s) | {"seconds": round(time.perf_counter() - t0)},
            "Baseline for adapter-v2-grpo-seed*. Same prompts and test sets.", series=ev)


def train(memory, steps=150, seed=1, G=8, lr=1e-4, val_every=25):
    """Minimal on-policy GRPO (Dr. GRPO form): per step, one training question, G samples at temperature 1,
    advantage A_i = r_i - mean(r), one gradient step on -sum_i A_i * log p(y_i) / (G * max_tokens).
    With one update per batch of samples the PPO ratio is 1, so clipping never acts and is left out.
    ponytail: TRL's GRPOTrainer did not finish one step in 7 min on this laptop (MPS), see run adapter-trl-attempt."""
    import random
    guard()
    OUT.mkdir(parents=True, exist_ok=True)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = OUT / f"lora-v2-{memory}-seed{seed}"
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEVICE)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng, data, log, t0 = random.Random(seed), items("train"), [], time.perf_counter()
    val, best = [], (-1.0, 0, None)  # (val greedy, step, LoRA weights): early stopping on the validation split only
    for step in range(1, steps + 1):
        it = rng.choice(data)
        enc = tok([tok.apply_chat_template(prompt(it, memory), tokenize=False, add_generation_prompt=True)] * G,
                  return_tensors="pt").to(DEVICE)
        n = enc["input_ids"].shape[1]
        model.eval()
        with torch.no_grad():
            seq = model.generate(**enc, max_new_tokens=96, do_sample=True, temperature=1.0, pad_token_id=tok.eos_token_id)
        comp = seq[:, n:]
        r = torch.tensor([float(answer(c) == truth(it["rule"])) for c in tok.batch_decode(comp, skip_special_tokens=True)])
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
        log.append({"step": step, "term": it["term"], "question": it["q"], "reward": r.mean().item(),
                    "updated": bool(adv.abs().sum() > 0), "loss": loss, "seconds": time.perf_counter() - t0})
        print(log[-1], flush=True)
        if step % val_every == 0 or step == steps:
            model.eval()
            v = evaluate(model, tok, memory, items("val"), k=0).greedy.mean()
            val.append({"step": step, "val_greedy": v})
            print("val", val[-1], flush=True)
            if v > best[0]:  # strictly better: ties keep the earlier step
                best = (v, step, {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad})
        pd.DataFrame(log).to_csv(OUT / f"progress-v2-{memory}-seed{seed}.csv", index=False)  # survives a crash
    secs = time.perf_counter() - t0
    with torch.no_grad():  # restore the checkpoint the validation split picked
        for n, p in model.named_parameters():
            if n in best[2]:
                p.copy_(best[2][n])
    model.save_pretrained(out)
    log, val = pd.DataFrame(log), pd.DataFrame(val)
    model.eval()
    ev = evaluate_all(model, tok)  # the test split is touched once, here
    s = table(ev)
    print(s)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(log.step, log.reward, "o", ms=3, color="#d6127e", alpha=.5, label="per step")
    ax.plot(log.step, log.reward.rolling(10, min_periods=1).mean(), color="#0d1c24", label="train reward, rolling 10")
    ax.plot(val.step, val.val_greedy, "s-", color="#257de0", label="validation greedy")
    ax.axvline(best[1], color="#6b6b6b", ls="--", lw=1)
    ax.set_ylim(-0.05, 1.05); ax.set_xlabel("GRPO step (1 question x 8 samples)"); ax.set_ylabel("share of samples right")
    ax.set_title(f"Adapter v2, memory = {memory}, seed {seed} (dashed = checkpoint kept)", fontsize=10); ax.legend(fontsize=8)
    log_run(f"adapter-v2-grpo-seed{seed}", "real", f"Harness adapter on clean splits: does it read the rule it is shown, also for changed rules and new terms? (seed {seed})",
            {"model": MODEL, "device": DEVICE, "hardware": HARDWARE, "seed": seed, "splits": {k: list(v) for k, v in SPLIT.items()},
             "test_sets": TEST_SETS, "val_every": val_every, "checkpoint": "best validation greedy, earliest on ties",
             "memory_in_training": memory, "steps": steps, "group": G, "lr": lr, "optimizer": "AdamW",
             "lora": "r 16, alpha 32, all linear", "loss": "Dr. GRPO, on-policy, 1 update per group, no KL",
             "max_new_tokens": 96, "temperature": 1.0, "dtype": "float32"},
            metrics_of(s)
            | {"train_minutes": round(secs / 60, 1), "steps_with_signal": int(log.updated.sum()), "best_step": best[1], "best_val": best[0],
               "reward_first10": round(log.reward.head(10).mean(), 3), "reward_last10": round(log.reward.tail(10).mean(), 3)},
            "Base model before training: run adapter-v2-base. LoRA weights in runs/_adapters (git-ignored).",
            series=log, plots={"reward.png": fig}, files={"eval.csv": ev.to_csv(index=False), "val.csv": val.to_csv(index=False)})


def check():
    assert answer("SELECT AVG(Age) FROM employees WHERE Age > 999") is None and answer("SELECT 7") == 7
    rows = answer("SELECT COUNT(*) FROM employees")
    for sql in ("DELETE FROM employees", "DROP TABLE employees", "BEGIN; SELECT bad", "SELECT 1; DROP TABLE employees"):
        assert answer(sql) is None and answer("SELECT COUNT(*) FROM employees") == rows, sql
    """No prompt quotes a question from another split; changed rules give counts the old rules do not."""
    pools = {sp: {QUESTIONS[t][i] for t in TERMS for i in r} for sp, r in SPLIT.items()}
    for sp, kind, mem in TEST_SETS:
        for it in items(sp, kind):
            text = str(prompt(it, "right"))
            assert not any(q in text for o, qs in pools.items() if o != sp for q in qs), (sp, kind, it["q"])
    assert all(truth(CHANGED_RULE[t]) != truth(GLOSSARY[t]) for t in TERMS)
    fake = pd.concat([pd.DataFrame({"greedy": [True], "pass_at_k": [True], "sample_rate": [1.0]}).assign(split=sp, rules=kd, memory=m)
                      for sp, kd, m in TEST_SETS])
    assert len(metrics_of(table(fake))) == 3 * len(TEST_SETS)  # the metrics line that broke seed 1 of the first v2 job
    print("check ok:", {f"{sp}/{kind}": len(items(sp, kind)) for sp, kind, _ in TEST_SETS})


if __name__ == "__main__":
    {"check": check, "base": base, "train": lambda: train(sys.argv[2], *map(int, sys.argv[3:5]))}[sys.argv[1]]()
