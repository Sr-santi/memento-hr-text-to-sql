"""Draws every figure of the register from the saved run data (run.json metrics, series.csv, eval.csv): one plot per run
that had none, plus overview.png. Re-running it changes no metrics. Palette: validated default categorical slots 1-2
(dataviz skill, references/palette.md) on white; grey for context bars.

    uv run python experiments/plots.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RUNS = Path(__file__).parent / "runs"
BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#c9c9c4", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT,
                     "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


def run(name_or_id):
    hits = sorted(p for p in RUNS.glob("2*") if p.name == name_or_id or p.name.endswith("-" + name_or_id))
    assert hits, name_or_id
    return hits


def metrics(folder):
    return json.loads((folder / "run.json").read_text())["metrics"]


def hbars(ax, labels, values, fmt="{:.2f}", highlight=(), xmax=1.0, title=None, xlabel=None):
    """Horizontal bars, one series, value labels at the bar ends; highlighted bars in the accent."""
    y = range(len(labels))[::-1]
    colors = [ORANGE if l in highlight else BLUE for l in labels]
    ax.barh(list(y), values, color=colors, height=0.62, edgecolor="white", linewidth=2)
    ax.set_yticks(list(y), labels)
    for yi, v in zip(y, values):
        ax.text(v + xmax * 0.01, yi, fmt.format(v), va="center", color=INK, fontsize=9)
    ax.set_xlim(0, xmax * 1.12)
    ax.grid(axis="y", visible=False)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    if xlabel:
        ax.set_xlabel(xlabel)


def save(fig, folder, name):
    fig.savefig(folder / name)
    plt.close(fig)
    print("wrote", (folder / name).relative_to(RUNS.parent))


def toy_sim():
    f = run("toy-sim-policies")[0]; m = metrics(f)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3))
    hbars(a, ["A cosine", "B course Q", "C Memento Q", "D cosine + Memento Q"],
          [m["warm_run2_A"], m["warm_run2_B"], m["warm_run2_C"], m["warm_run2_D"]], highlight=["B course Q"],
          title="Warm bank, Rising Star run 2 (200 seeds)", xlabel="success")
    errs = [0, 10, 20, 30]
    b.plot(errs, [m[f"late_err{e}"] for e in errs], "o-", color=BLUE, lw=2, ms=6)
    for e in errs:
        b.annotate(f"{m[f'late_err{e}']:.2f}", (e, m[f"late_err{e}"]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
    b.set_ylim(0.6, 1.0); b.set_xticks(errs, [f"{e}%" for e in errs]); b.set_xlabel("evaluator error rate")
    b.set_ylabel("success, last 10 of 40"); b.set_title("Evaluator errors cap success (cosine)", loc="left", fontsize=11)
    save(fig, f, "policies.png")


def one_step():
    f = run("one-adam-step")[0]
    fig, ax = plt.subplots(figsize=(6, 3))
    steps = ["start", "after r=0", "after r=1", "after r=1 again"]
    trained, other = [0.499, 0.083, 0.259, 0.495], [0.496, 0.479, 0.485, 0.490]  # from output.txt
    ax.plot(range(4), trained, "o-", color=ORANGE, lw=2, ms=6, label="pair being trained")
    ax.plot(range(4), other, "o-", color=BLUE, lw=2, ms=6, label="unrelated pair")
    for i, v in enumerate(trained):
        ax.annotate(f"{v:.3f}", (i, v), xytext=(0, -14 if i == 1 else (-16 if i == 3 else 7)), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(4), steps); ax.set_ylim(0, 0.6); ax.set_ylabel("Q (predicted reward)")
    ax.set_title("One Adam step moves the trained pair hard, others barely", loc="left", fontsize=11); ax.legend(frameon=False)
    save(fig, f, "q_per_step.png")


def notebook_run():
    f = run("notebook-pdf-and-warm-bank")[0]; m = metrics(f)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    labels = ["PDF test, run 1", "PDF test, run 2", "Warm bank, course rule", "Warm bank, Memento"]
    vals = [m["pdf_run1_answer"], m["pdf_run2_answer"], m["warm_step6_notebook"], m["warm_step6_memento"]]
    hbars(ax, labels, vals, fmt="{:.0f}", highlight=["PDF test, run 2", "Warm bank, Memento"], xmax=150,
          title="Answers to the Rising Star question (right answer = 30)", xlabel="employees counted")
    ax.axvline(30, color=INK, lw=1, ls="--"); 
    save(fig, f, "answers.png")


def jev():
    f = run("jev-accuracy")[0]; df = pd.read_csv(f / "series.csv")
    df["expected"] = df["expected"].fillna("none (other HR)")
    g = df.groupby("expected").ok.agg(["sum", "size"])
    fig, ax = plt.subplots(figsize=(6, 2.4))
    hbars(ax, [f"{t} (n={n})" for t, n in zip(g.index, g["size"])], list(g["sum"] / g["size"]), fmt="{:.0%}",
          title="Jev names the right term: 36/36")
    save(fig, f, "accuracy_by_term.png")


def pass_at_k():
    f = run("planner-pass-at-k")[0]; df = pd.read_csv(f / "series.csv")
    truth = {"Flight Risk": 6, "Rising Star": 30, "Stagnant Role": 181}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=False)
    for ax, (term, g) in zip(axes, df.groupby("term")):
        qs = list(dict.fromkeys(g.question))
        for qi, q in enumerate(qs):
            a = g[g.question == q].answer.dropna()
            ax.scatter(a, [qi] * len(a), s=40, color=BLUE, alpha=0.55, edgecolor="white", linewidth=1)
        ax.axvline(truth[term], color=ORANGE, lw=2)
        ax.set_yticks(range(len(qs)), [f"q{i + 1}" for i in range(len(qs))]); ax.set_title(f"{term} (right = {truth[term]}, orange line)", loc="left", fontsize=10)
        ax.set_xlabel("answer (8 samples per question)"); ax.grid(axis="y", visible=False)
    fig.suptitle("Without memory, 0 of 96 samples hit the right count", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, f, "samples.png")


def adapter_base(folder):
    df = pd.read_csv(folder / "series.csv")
    s = df.groupby("memory")[["greedy", "pass_at_k", "sample_rate"]].mean()
    fig, ax = plt.subplots(figsize=(7, 2.8))
    cols, names = ["greedy", "pass_at_k", "sample_rate"], ["greedy answer right", "any of 8 samples right (pass@8)", "share of samples right"]
    y = range(len(cols))[::-1]
    for k, (mem, color) in enumerate((("none", BLUE), ("right", ORANGE))):
        vals = [s.loc[mem, c] for c in cols]
        ax.barh([yi + (0.2 if k == 0 else -0.2) for yi in y], vals, height=0.38, color=color, edgecolor="white", linewidth=2,
                label="no memory" if mem == "none" else "rule shown in memory")
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi + (0.2 if k == 0 else -0.2), f"{v:.0%}", va="center", fontsize=9, color=INK)
    hw = json.loads((folder / "run.json").read_text())["config"].get("hardware", "Apple M5 (MPS)")
    ax.set_yticks(list(y), names); ax.set_xlim(0, 1.05); ax.grid(axis="y", visible=False); ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"Qwen2.5-Coder-0.5B before training, 30 questions ({hw})", loc="left", fontsize=11)
    save(fig, folder, "base_rates.png")


def trl():
    f = run("adapter-trl-attempt")[0]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    labels = ["generate 8 answers", "forward pass", "backward pass (fp32)", "backward pass (bf16)", "load model (11% memory free)"]
    vals = [2.6, 0.3, 70, 99, 175]  # run.json metrics, hand-timed 2026-12-18
    hbars(ax, labels, vals, fmt="{:g} s", highlight=["backward pass (fp32)", "backward pass (bf16)"], xmax=180,
          title="One GRPO step on the laptop GPU (Apple M5, MPS)", xlabel="seconds")
    save(fig, f, "step_timing.png")


def crash():
    f = run("adapter-grpo-right-crash")[0]
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 4.4), height_ratios=[1.4, 1])
    events = [("06:40", 40, "training starts"), ("06:51:40", 51 + 40 / 60, "display off"), ("~06:53:40", 53 + 40 / 60, "system tries to sleep"),
              ("06:54:15", 54.25, "sleep times out: kernel panic"), ("06:56", 56.7, "restart logged")]
    a.hlines(0, 39, 57.5, color=GREY, lw=2)
    for k, (t, x, label) in enumerate(events):
        c = ORANGE if "panic" in label else BLUE
        a.plot(x, 0, "o", color=c, ms=8, mec="white", mew=1.5)
        a.annotate(f"{t}\n{label}", (x, 0), xytext=(0, [14, -34, 40, -60, 14][k]), textcoords="offset points", ha="center", fontsize=8.5)
    a.set_xlim(38, 58.5); a.set_ylim(-1.6, 1.6); a.axis("off"); a.set_title("2026-12-18, from pmset log and the panic report", loc="left", fontsize=11)
    parts = [("wired (GPU job)", 8.6, ORANGE), ("compressed", 4.2, BLUE), ("other in use", 17.18 - 8.6 - 4.2 - 0.014, GREY), ("free", 0.014, "white")]
    left = 0
    for label, v, c in parts:
        b.barh(0, v, left=left, color=c, edgecolor="white", linewidth=2, height=0.5)
        if v > 1:
            b.text(left + v / 2, 0, f"{label}\n{v:.1f} GB", ha="center", va="center", fontsize=8.5, color="white" if c != GREY else INK)
        left += v
    b.text(17.3, 0, "free: 14 MB", va="center", fontsize=8.5, color=INK)
    b.set_xlim(0, 20); b.set_yticks([]); b.set_xlabel("GB of 17 GB unified memory at the panic"); b.grid(False)
    save(fig, f, "timeline_memory.png")


def adapter_before_after():
    before = pd.read_csv(run("20261218-1531-adapter-base-model")[0] / "series.csv")
    f = run("adapter-grpo-right")[0]; after = pd.read_csv(f / "eval.csv")
    b = before[before.i >= 6].groupby("memory").greedy.mean()  # same 12 held-out paraphrases
    a = after[after.split == "held-out"].groupby("memory").greedy.mean()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    labels = ["rule shown, before", "rule shown, after", "no memory, before", "no memory, after"]
    hbars(ax, labels, [b["right"], a["right"], b["none"], a["none"]], fmt="{:.0%}", highlight=["rule shown, after"],
          title="Greedy SQL right on 12 held-out paraphrases (Tesla T4)", xlabel="share right")
    save(fig, f, "before_after.png")


def overview():
    q = metrics(run("real-stream-approaches")[0]); e9 = metrics(run("real-stream-30")[0])
    cal = metrics(run("planner-calibration")[0]); bench = metrics(run("bench-q-variants")[0])
    before = pd.read_csv(run("20261218-1531-adapter-base-model")[0] / "series.csv")
    after = pd.read_csv(run("adapter-grpo-right")[0] / "eval.csv")
    fig, axes = plt.subplots(3, 2, figsize=(13, 10.6))
    hbars(axes[0, 0], ["glossary in prompt", "lessons notes", "Memento retrieval", "course rule"],
          [q["success glossary"], q["success notes"], q["success memento"], e9["success notebook"]], fmt="{:.0%}",
          highlight=["lessons notes"], title="Real stream, 30 questions (E9, E12)")
    hbars(axes[0, 1], ["none", "other terms", "right rule", "poisoned", "right + poisoned"],
          [cal["p_none"], cal["p_other"], cal["p_right"], cal["p_poison"], cal["p_mixed"]], fmt="{:.0%}",
          highlight=["right rule"], title="Planner success by what memory shows (E4, n=18 each)")
    late = lambda v: float(bench[f"late[e=0.3] {v}"].split(" ")[0])
    names = {"oracle": "oracle", "cosine": "cosine", "loop-replay": "cosine + looped tf", "mlp-memento": "cosine + MLP Q",
             "mlp-replay": "MLP + replay", "mlp-replay-explore": "MLP + exploration", "loop-only-replay": "looped tf alone",
             "mlp-notebook": "course rule"}
    hbars(axes[1, 0], list(names.values()), [late(k) for k in names], highlight=["cosine + looped tf"],
          title="Simulated retrievers, evaluator error 30% (E7, 40 seeds)")
    b = before[before.i >= 6].groupby("memory").greedy.mean(); a = after[after.split == "held-out"].groupby("memory").greedy.mean()
    hbars(axes[1, 1], ["rule shown, before", "rule shown, after", "no memory, after"], [b["right"], a["right"], a["none"]],
          fmt="{:.0%}", highlight=["rule shown, after"], title="Harness adapter, 0.5B model, held-out (E15, E16)")
    clean = lambda d: d[(d.split == "test") & (d.memory == "right")]
    v2 = clean(pd.concat([pd.read_csv(f / "eval.csv") for f in RUNS.glob("*-adapter-v2-grpo-seed*")])).groupby("rules").greedy.mean()
    hbars(axes[2, 0], ["original rules", "changed rules", "new terms"], [v2["orig"], v2["changed"], v2["new"]], fmt="{:.0%}",
          title="Harness adapter on clean test sets (E19, 3 seeds)", highlight=["new terms"])
    late = clean(pd.read_csv(run("async-sql")[0] / "eval.csv")).groupby("arm").right.mean()
    hbars(axes[2, 1], ["fresh", "2 steps late", "8 steps late", "8 late, corrected"], [late[k] for k in ("sync", "lag2", "lag8", "lag8-fix")],
          fmt="{:.0%}", highlight=["2 steps late"], title="Adapter trained on late samples (E21, 3 seeds)")
    fig.suptitle("What each experiment measured (share right)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(RUNS.parent / "overview.png"); plt.close(fig); print("wrote overview.png")


def adapter_v2():
    """Greedy accuracy per test set: base model vs each trained seed (dots) and their mean (bar)."""
    base = sorted(RUNS.glob("*-adapter-v2-base"))
    seeds = sorted(RUNS.glob("*-adapter-v2-grpo-seed*"))
    if not base or not seeds:
        return
    key = ["split", "rules", "memory"]
    b = pd.read_csv(base[-1] / "series.csv").groupby(key, sort=False).greedy.mean()
    per = pd.concat([pd.read_csv(f / "eval.csv").assign(seed=f.name[-1]) for f in seeds])
    a = per.groupby(key + ["seed"], sort=False).greedy.mean().unstack()
    names = {("train", "orig", "right"): "train, rule shown", ("val", "orig", "right"): "validation, rule shown",
             ("test", "orig", "right"): "TEST, rule shown", ("test", "orig", "none"): "TEST, no memory",
             ("test", "changed", "right"): "TEST, changed rule shown", ("test", "new", "right"): "TEST, new term shown"}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = list(range(len(names)))[::-1]
    for yi, k in zip(y, names):
        ax.barh(yi + 0.2, b[k], height=0.36, color=GREY, edgecolor="white", linewidth=2, label="before training" if yi == y[0] else None)
        ax.barh(yi - 0.2, a.loc[k].mean(), height=0.36, color=BLUE, edgecolor="white", linewidth=2, label=f"after, mean of {a.shape[1]} seeds" if yi == y[0] else None)
        ax.plot(a.loc[k].values, [yi - 0.2] * a.shape[1], "o", color=ORANGE, ms=6, mec="white", mew=1.5, label="each seed" if yi == y[0] else None)
        ax.text(1.05, yi - 0.2, f"{a.loc[k].mean():.0%}", va="center", fontsize=9); ax.text(1.05, yi + 0.2, f"{b[k]:.0%}", va="center", fontsize=9, color=SOFT)
    ax.set_yticks(y, list(names.values())); ax.set_xlim(0, 1.14); ax.grid(axis="y", visible=False)
    ax.set_xlabel("greedy SQL right"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9)
    ax.set_title("Harness adapter v2: clean splits, 150 GRPO steps, Tesla T4", loc="left", fontsize=11)
    save(fig, seeds[-1], "test_sets.png")


if __name__ == "__main__":
    adapter_v2()
    toy_sim(); one_step(); notebook_run(); jev(); pass_at_k(); trl(); crash(); adapter_before_after(); overview()
    for folder in run("adapter-base-model"):
        adapter_base(folder)
