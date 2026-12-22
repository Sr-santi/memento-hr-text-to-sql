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
NAME = {"old-sampler": "age 0, default sampler", "sync": "age 0", "lag2": "age 2", "lag8": "age 8", "lag8-fix": "age 8, corrected"}


def faulty(parts):
    """(arm, seed) pairs whose stored scores differ from a fresh score of the same SQL: the database broke during that run."""
    import adapter
    rule = {(k, it["q"]): it["rule"] for sp, k, _ in adapter.TEST_SETS for it in adapter.items(sp, k)}
    bad = lambda g: any(len(r.answer) < 300 and r.right != (adapter.answer(r.answer) == adapter.truth(rule[r.rules, r.question]))  # 300 = cut when saved
                        for r in g.fillna({"answer": ""}).itertuples())
    return {key for key, g in parts.items() if bad(g)}


def read(kind, void):
    """Arms ran in separate jobs, so one seed is spread over several files; an arm rerun after a crash replaces the old one."""
    parts = {}
    for f in sorted(SRC.glob(f"{kind}-sql*seed[123].csv"), key=lambda f: (len(f.stem), f.stem)):
        for key, g in pd.read_csv(f).groupby(["arm", "seed"], sort=False):
            parts[key] = g
    full = max(len(g) for g in parts.values())
    assert all(len(g) == full for g in parts.values()), {k: len(g) for k, g in parts.items()}
    if kind == "eval":
        void |= faulty(parts)
    return pd.concat([parts[(a, s)] for a in NAME for s in SEEDS if (a, s) in parts and (a, s) not in void])


def curves(t):
    from compare import PAPER
    dash = {"old-sampler": ":", "lag8-fix": "--"}
    with plt.rc_context(PAPER):
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.9))
        for arm, g in t.groupby("arm", sort=False):
            for a, col, k in ((ax[0], "reward", 100), (ax[1], "drift", 1)):
                m = k * g.pivot(index="step", columns="seed", values=col).mean(axis=1).rolling(5, min_periods=1).mean()
                a.plot(m.index, m, color=COL[arm], lw=1.6, ls=dash.get(arm, "-"), label=NAME[arm])
        ax[0].set_title("(a) Correct training samples (%)", fontsize=12.5, loc="left")
        ax[1].set_title("(b) Difference between current and older weights", fontsize=12.5, loc="left")
        ax[1].set_ylabel(r"mean $|\log(\pi_{now}\,/\,\pi_{gen})|$ per sample")
        ax[1].set_yscale("symlog", linthresh=1)
        for a in ax:
            a.set_xlabel("Training step")
            a.set_ylim(bottom=0)
            a.set_xlim(0, 41)
            a.grid(True, color="#d9d9d9", lw=0.6)
            a.tick_params(direction="in", top=True, right=True, which="both")
        fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=11)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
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
    ax.hist([mis["sql model defaults"], mis["sql plain"]], bins=20, color=[COL["lag8"], COL["sync"]], label=["default sampler", "plain sampler"])
    ax.set_xlabel("|log(trained probability / sampled probability)| per answer"); ax.set_ylabel("answers (of 64)"); ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    q = b[b.env == "sql"]
    log_run("sampler-mismatch", "real", "Did our own GRPO runs train on off-policy samples?", cfg | {"questions": 8, "samples": 8},
            {f"mean |log ratio|, {k}": round(v.mean(), 4) for k, v in mis.items()} | {f"max |log ratio|, {k}": round(v.max(), 4) for k, v in mis.items()}
            | {f"greedy right, {d}": f"{int(g.right.sum())}/{len(g)}" for d, g in q.groupby("decoding")} | {"usd": 0.02},
            "Yes, a little: generate() kept the model's top_p 0.8, top_k 20 and repetition penalty 1.05.",
            series=pd.DataFrame(mis), plots={"mismatch.png": fig}, files={"base.csv": q.drop(columns=["over", "breaks_policy"], errors="ignore").to_csv(index=False)})
    void = set()  # filled while reading the answers
    e, t = read("eval", void), read("train", void)
    print("left out, scores not reproducible:", sorted(void) or "none")
    e = e.drop(columns=["over", "breaks_policy"], errors="ignore")
    last = t[t.step > t.step.max() - 10].groupby("arm", sort=False)
    log_run("async-sql", "real", "Does training on late (off-policy) samples hurt, and does the correction help?",
            cfg | {"steps": int(t.step.max()), "lr": 1e-4, "arms": NAME},
            scores(e) | {f"{a} reward, last 10 steps": round(v, 3) for a, v in last.reward.mean().items()}
            | {f"{a} max importance weight": round(v, 1) for a, v in t.groupby("arm", sort=False).w_max.max().items()} | {"usd": 1.23},
            "Sample age is simulated: each batch is generated with the LoRA weights of N updates before.",
            series=t, plots={"curves.png": curves(t)}, files={"eval.csv": e.to_csv(index=False)})


if __name__ == "__main__":
    main()
