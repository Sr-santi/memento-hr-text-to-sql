"""Logs the async_rl.py results in the register (one run per question, not per arm) and draws their plots.
    hf buckets sync hf://buckets/USER/memento-hr-runs/async experiments/runs/_async
    uv run python experiments/async_report.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from track import log_run

SRC = Path(__file__).parent / "runs" / "_async"
SEEDS = (1, 2, 3)
COL = {"old-sampler": "#8a8a85", "sync": "#257de0", "lag2": "#18794a", "lag8": "#f47230", "lag8-fix": "#d6127e"}
NAME = {"old-sampler": "sync, old sampler (E19)", "sync": "sync", "lag2": "2 steps late", "lag8": "8 steps late", "lag8-fix": "8 steps late, corrected"}
WHEN = "2026-12-22 "


def read(kind):
    """Arms ran in separate jobs, so one seed is spread over several files; an arm rerun after a crash replaces the old one."""
    parts = {}
    for f in sorted(SRC.glob(f"{kind}-sql*seed[123].csv"), key=lambda f: (len(f.stem), f.stem)):
        for key, g in pd.read_csv(f).groupby(["arm", "seed"], sort=False):
            parts[key] = g
    full = max(len(g) for g in parts.values())
    assert all(len(g) == full for g in parts.values()), {k: len(g) for k, g in parts.items()}
    return pd.concat([parts[(a, s)] for a in NAME for s in SEEDS if (a, s) in parts])


def curves(t):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for arm, g in t.groupby("arm", sort=False):
        m = g.pivot(index="step", columns="seed", values="reward").mean(axis=1).rolling(5, min_periods=1).mean()
        ax[0].plot(m.index, m, color=COL[arm], lw=2, label=NAME[arm])
        k = g.pivot(index="step", columns="seed", values="drift").mean(axis=1).rolling(5, min_periods=1).mean()
        ax[1].plot(k.index, k, color=COL[arm], lw=2, label=NAME[arm])
    ax[0].set_title("Training reward (mean of 3 seeds, rolling 5)", fontsize=10, loc="left")
    ax[1].set_title("Off-policy gap: mean |log(trained / sampled)| per answer", fontsize=10, loc="left")
    for a in ax:
        a.set_xlabel("GRPO step (4 questions x 8 samples)")
        a.set_ylim(bottom=0)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def scores(e):
    s = e.groupby(["arm", "split", "rules", "memory"], sort=False).right.agg(["sum", "size"]).astype(int)
    return {f"{a} | {sp}/{r}/{m}": f"{k}/{n}" for (a, sp, r, m), (k, n) in s.iterrows()}


def main():
    cfg = {"model": "Qwen2.5-Coder-0.5B-Instruct", "hardware": "A10G (HF Jobs a10g-small)", "seeds": SEEDS, "questions_per_step": 4, "group": 8,
           "lora": "r 16, alpha 32, all linear", "optimizer": "AdamW", "checkpoint": "last step (none picked)", "dtype": "float32"}
    b = pd.read_csv(SRC / "base.csv")
    mis = {f"sql {s}": pd.read_csv(SRC / f"mismatch-sql-{s.replace(' ', '-')}.csv").log_ratio.abs() for s in ("model defaults", "plain")}
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist([mis["sql model defaults"], mis["sql plain"]], bins=20, color=[COL["lag8"], COL["sync"]], label=["model's default filters (E16, E19)", "plain sampling (now)"])
    ax.set_xlabel("|log(trained probability / sampled probability)| per answer"); ax.set_ylabel("answers (of 64)"); ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    q = b[b.env == "sql"]
    log_run("sampler-mismatch", "real", "Did our own GRPO runs train on off-policy samples?", cfg | {"questions": 8, "samples": 8},
            {f"mean |log ratio|, {k}": round(v.mean(), 4) for k, v in mis.items()} | {f"max |log ratio|, {k}": round(v.max(), 4) for k, v in mis.items()}
            | {f"greedy right, {d}": f"{int(g.right.sum())}/{len(g)}" for d, g in q.groupby("decoding")} | {"usd": 0.02},
            "Yes, a little: generate() kept the model's top_p 0.8, top_k 20 and repetition penalty 1.05.",
            series=pd.DataFrame(mis), plots={"mismatch.png": fig}, files={"base.csv": q.drop(columns=["over", "breaks_policy"], errors="ignore").to_csv(index=False)}, when=WHEN + "11:51")
    t, e = read("train"), read("eval").drop(columns=["over", "breaks_policy"], errors="ignore")
    last = t[t.step > t.step.max() - 10].groupby("arm", sort=False)
    log_run("async-sql", "real", "Does training on late (off-policy) samples hurt, and does the correction help?",
            cfg | {"steps": int(t.step.max()), "lr": 1e-4, "arms": NAME},
            scores(e) | {f"{a} reward, last 10 steps": round(v, 3) for a, v in last.reward.mean().items()}
            | {f"{a} max importance weight": round(v, 1) for a, v in t.groupby("arm", sort=False).w_max.max().items()} | {"usd": 1.23},
            "Late samples are simulated: each batch is generated with the LoRA weights of N steps ago.",
            series=t, plots={"curves.png": curves(t)}, files={"eval.csv": e.to_csv(index=False)}, when=WHEN + "12:01")


if __name__ == "__main__":
    main()
