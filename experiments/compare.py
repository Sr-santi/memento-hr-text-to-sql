"""Side-by-side results: one table per decision, every option scored with the same metric on the same questions
(or seeds), against one baseline. Writes experiments/results.md (shown in both READMEs) and experiments/compare.png.

Comparisons are paired: two options answered the same questions (or ran the same seeds, with common random numbers),
so the difference is computed per question / seed and its 95% interval comes from a paired bootstrap
(10,000 resamples, fixed seed). Accuracy intervals are Wilson; simulated scores are mean ± 1.96·SE over seeds.

    uv run python experiments/compare.py
"""
import re
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RUNS = HERE / "runs"
BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#c9c9c4", "#1f1f1f", "#6b6b6b"


def series(name, file="series.csv"):
    return pd.read_csv(sorted(RUNS.glob(f"*-{name}"))[-1] / file)


def wilson(k, n, z=1.96):
    p = k / n
    c, h, d = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)), 1 + z * z / n
    return (c - h) / d, (c + h) / d


def paired(a, b, reps=10_000):
    """mean(a - b) over paired items, with a 95% bootstrap interval."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(0).integers(len(diff), size=(reps, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
    return diff.mean(), lo, hi


def verdict(d, lo, hi):
    if lo == hi == 0:
        return "identical answers"
    if lo > 0:
        return "**better**"
    if hi < 0:
        return "**worse**"
    return "no clear difference"


def proportion_table(options, base):
    """options: {label: 0/1 array over the same items}. Returns rows for the table and the plot."""
    rows = []
    for label, x in options.items():
        x = np.asarray(x, float)
        lo, hi = wilson(x.sum(), len(x))
        row = {"option": label, "score": f"{int(x.sum())}/{len(x)} = {x.mean():.0%}", "ci": f"{lo:.0%}–{hi:.0%}", "mean": x.mean()}
        if label == base:
            row |= {"delta": "baseline", "verdict": "", "d": (0, 0, 0)}
        else:
            d = paired(x, options[base])
            row |= {"delta": f"{d[0]:+.0%} ({d[1]:+.0%} to {d[2]:+.0%})", "verdict": verdict(*d), "d": d}
        rows.append(row)
    return rows


def mean_table(options, base):
    """options: {label: per-seed scores over the same seeds}."""
    rows = []
    for label, x in options.items():
        x = np.asarray(x, float)
        se = 1.96 * x.std(ddof=1) / sqrt(len(x))
        row = {"option": label, "score": f"{x.mean():.3f}", "ci": f"± {se:.3f}", "mean": x.mean()}
        if label == base:
            row |= {"delta": "baseline", "verdict": "", "d": (0, 0, 0)}
        else:
            d = paired(x, options[base])
            row |= {"delta": f"{d[0]:+.3f} ({d[1]:+.3f} to {d[2]:+.3f})", "verdict": verdict(*d), "d": d}
        rows.append(row)
    return rows


def decisions():
    out = []

    # 1. How should the planner get the glossary? Same 30-question stream (seed 0), real LLM, exact evaluator.
    e9, e12 = series("real-stream-30"), series("real-stream-approaches")
    ok = lambda df, m: df[df["mode"] == m].sort_values("step").reward.values
    out.append(dict(
        title="How should the planner get the glossary?", base="Memento retrieval",
        answer="Glossary in the prompt when it is written down; otherwise lessons notes or Memento (tied)",
        setup="Real LLM, the same 30-question stream for every option, exact evaluator. Score = answers right. Runs E9, E12.",
        rows=proportion_table({"Course rule (notebook credit)": ok(e9, "notebook"), "Memento retrieval": ok(e12, "memento"),
                               "Lessons notes in the prompt": ok(e12, "notes"), "Full glossary in the prompt": ok(e12, "glossary")},
                              "Memento retrieval"),
        note="Lessons notes won 2 questions Memento missed and lost none, but 30 questions are too few to call it. "
             "Memento ran twice on this stream (E9 and E12): 25/30 both times. The glossary in the prompt is the ceiling, "
             "but needs the glossary written down beforehand; notes and Memento learn it from the evaluator."))

    # 2. Which retriever? Simulated planner (measured in E4), evaluator error 0.3, clean test seeds 1000-1039.
    t = series("bench-test-fresh-seeds")
    by = lambda v: t[t.variant == v].sort_values("seed").late.values
    names = {"cosine": "Cosine similarity (no training)", "oracle": "Oracle (knows the right case)",
             "mlp-memento": "Cosine + MLP Q-network", "loop-replay": "Cosine + looped transformer Q",
             "mlp-replay": "MLP Q + replay", "mlp-replay-explore": "MLP Q + replay + exploration",
             "loop-only-replay": "Looped transformer Q alone", "mlp-notebook": "Course rule (notebook credit)"}
    out.append(dict(
        title="Which retriever should pick the 2 cases shown?", base=names["cosine"],
        answer="Cosine similarity: no learned Q-network beats it",
        setup="Simulated stream of 60 questions, evaluator wrong 30% of the time, 40 test seeds (1000-1039) that no "
              "setting was tuned on, common random numbers. Score = success on questions 41-60. Run E17 (E7 agrees).",
        rows=mean_table({names[k]: by(k) for k in names}, names["cosine"]),
        note="No learned Q-network beats cosine; the oracle shows the most any retriever could add (+0.04)."))

    # 3. What must memory show the planner? Same 18 questions per condition, real LLM.
    c = series("planner-calibration")
    cond = lambda k: c[c.condition == k].sort_values(["term", "question"]).success.values
    out.append(dict(
        title="What does the planner need to see in memory?", base="Nothing",
        answer="A case whose feedback states the right rule",
        setup="Real LLM, the same 18 questions under each condition. Score = answers right. Run E4.",
        rows=proportion_table({"Nothing": cond("none"), "Cases about other terms": cond("other"),
                               "Only a wrong (poisoned) rule": cond("poison"), "The right rule": cond("right"),
                               "Right rule + poisoned rule": cond("mixed")}, "Nothing"),
        note="Only the right rule helps, so the retriever's one job is to surface it."))

    # 4. Train the model itself (harness adapter)? Same test questions before and after; after = mean of 3 seeds.
    b, a = series("adapter-v2-base"), pd.concat(
        [pd.read_csv(f / "eval.csv") for f in sorted(RUNS.glob("*-adapter-v2-grpo-seed*"))])
    key = ["split", "rules", "memory", "question"]
    pair = b.merge(a.groupby(key).greedy.mean().rename("after").reset_index(), on=key)
    rows = []
    for label, (sp, kd, mem) in {"Test, rule shown": ("test", "orig", "right"), "Test, changed rule shown": ("test", "changed", "right"),
                                 "Test, new term shown": ("test", "new", "right"), "Test, no memory": ("test", "orig", "none")}.items():
        g = pair[(pair.split == sp) & (pair.rules == kd) & (pair.memory == mem)]
        d = paired(g.after, g.greedy.astype(float))
        k = int(round(g.after.sum() * 3))
        lo, hi = wilson(k, 3 * len(g))
        rows.append({"option": label, "score": f"{g.greedy.mean():.0%} → {k}/{3 * len(g)} = {g.after.mean():.0%}",
                     "ci": f"{lo:.0%}–{hi:.0%}", "mean": g.after.mean(),
                     "delta": f"{d[0]:+.0%} ({d[1]:+.0%} to {d[2]:+.0%})", "verdict": verdict(*d), "d": d})
    out.append(dict(
        title="Does training a LoRA adapter with GRPO help a small model?", base="before training",
        answer="Yes, when memory shows the rule (also changed rules, new terms); no effect without memory",
        setup="Qwen2.5-Coder-0.5B, greedy SQL. Before = base model (E18); after = adapter, 3 seeds pooled (E19). "
              "Same test questions, never trained on; validation picked the checkpoint.",
        rows=rows, cols=("Before → after", "95% interval (after)"),
        note="It learns to copy whatever rule memory shows, even changed rules and new terms. Without memory it stays at 0."))

    # 5. Should a case's embedding include the evaluator's feedback? Same seeds, cosine retriever.
    ct = series("bench-case-text")
    # no seed column in this run's file: rows are in job order, seeds 0-39 within each group (Pool.map keeps order)
    cs = lambda e, k: ct[(ct.variant == "cosine") & (ct.e == e) & (ct.case_text == k)]
    rows = []
    for e in (0.1, 0.3):
        for metric, label in (("late", "success"), ("poison_shown", "poisoned cases shown (lower is better)")):
            x, y = cs(e, "plan+feedback")[metric].values, cs(e, "plan")[metric].values
            d = paired(x, y)
            good = d if metric == "late" else (-d[0], -d[2], -d[1])  # fewer poisoned cases is better
            rows.append({"option": f"e = {e}, {label}", "score": f"{y.mean():.3f} → {x.mean():.3f}", "ci": "", "mean": x.mean(),
                         "delta": f"{d[0]:+.3f} ({d[1]:+.3f} to {d[2]:+.3f})", "verdict": verdict(*good), "d": d})
    out.append(dict(
        title="Should a case's embedding include the evaluator's feedback?", base="plan only",
        answer="Yes: half as many poisoned cases shown",
        setup="Simulated, cosine retriever, 40 seeds, plan-only text vs plan + feedback text, same seeds. Run E8.",
        rows=rows, cols=("Plan only → plan + feedback", ""),
        note="Feedback in the text halves the poisoned cases shown; the gain in success is small and not certain at e = 0.3."))
    return out


def order(d):  # best first, except tables whose rows are different test sets
    return d["rows"] if "cols" in d else sorted(d["rows"], key=lambda r: -r["mean"])


def markdown(ds):
    lines = ["## Results: which option was better",
             "",
             "Each table answers one decision. Every option is scored with the **same metric on the same questions (or seeds)**, "
             "so rows can be compared directly. **Δ vs baseline** is the paired difference with its 95% interval: "
             "*better* or *worse* only when the whole interval is on one side of 0. Generated by `experiments/compare.py` "
             "from the saved runs; details per run in [EXPERIMENTS.md](EXPERIMENTS.md).",
             "",
             "| # | Decision | Better option | Compared on |", "|---|---|---|---|"]
    for i, d in enumerate(ds, 1):
        lines.append(f"| {i} | {d['title']} | {d['answer']} | {d['setup'].split('. Score')[0].split('. Run')[0]} |")
    lines += ["", "![](compare.png)", ""]
    for i, d in enumerate(ds, 1):
        c1, c2 = d.get("cols", ("Score", "95% interval"))
        lines += [f"### {i}. {d['title']}", "", d["setup"], "",
                  f"| Option | {c1} | {c2} | Δ vs {d['base']} | Verdict |".replace("|  |", "| |"), "|---|---|---|---|---|"]
        for r in order(d):
            lines.append(f"| {r['option']} | {r['score']} | {r['ci']} | {r['delta']} | {r['verdict']} |")
        lines += ["", d["note"], ""]
    return "\n".join(lines)


def plot(ds):
    fig, axes = plt.subplots(len(ds), 1, figsize=(9, 4 + 0.42 * sum(len(d["rows"]) for d in ds)),
                             height_ratios=[len(d["rows"]) for d in ds])
    for i, (ax, d) in enumerate(zip(axes, ds), 1):
        rows = [r for r in order(d) if r["delta"] != "baseline"]
        y = range(len(rows))[::-1]
        for yi, r in zip(y, rows):
            m, lo, hi = r["d"]
            c = BLUE if "better" in r["verdict"] else ORANGE if "worse" in r["verdict"] else GREY
            ax.plot([lo, hi], [yi, yi], color=c, lw=2.5, solid_capstyle="round")
            ax.plot(m, yi, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(list(y), [r["option"] for r in rows], fontsize=9)
        ax.set_title(f"{i}. {d['title']}\n    Δ vs {d['base']}", loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("difference vs baseline, 95% interval (blue = better, orange = worse, grey = unclear)")
    fig.tight_layout()
    fig.savefig(HERE / "compare.png", dpi=130)
    plt.close(fig)


def check():
    assert verdict(0.1, 0.02, 0.2) == "**better**" and verdict(0, -0.1, 0.1) == "no clear difference"
    assert paired([1, 1, 0], [1, 1, 0])[0] == 0
    lo, hi = wilson(12, 12)
    assert 0.75 < lo < 0.77 and abs(hi - 1) < 1e-9


if __name__ == "__main__":
    check()
    ds = decisions()
    md = markdown(ds)
    (HERE / "results.md").write_text(md + "\n")
    plot(ds)
    readme = HERE.parent / "README.md"
    text = readme.read_text()
    block = "<!-- results:start -->\n" + md.replace("](compare.png)", "](experiments/compare.png)").replace(
        "](EXPERIMENTS.md)", "](experiments/EXPERIMENTS.md)").replace("## Results", "## Results", 1) + "\n<!-- results:end -->"
    text = re.sub(r"<!-- results:start -->.*<!-- results:end -->", lambda _: block, text, flags=re.S) \
        if "<!-- results:start -->" in text else text.replace("\n## Run\n", "\n" + block + "\n\n## Run\n", 1)
    readme.write_text(text)
    import json
    from track import REGISTRY, render
    render([json.loads(l) for l in REGISTRY.read_text().splitlines()])
    print(md)
