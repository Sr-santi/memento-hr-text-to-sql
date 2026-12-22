"""Builds every table and figure from the saved runs, so no number in the documents is typed by hand twice.

It fills the marked blocks of README.md, experiments/README.md and experiments/EXPERIMENTS.md, and writes
experiments/PROMPTS.md, experiments/results.png and the table images in experiments/tables/.

- Experiments on questions: % of questions correct, 95% Wilson interval.
- Simulated experiments: % correct per seed, mean over seeds, 95% interval = mean ± 1.96 standard errors.
- "Tied with best" or "below best": paired difference with the best option over the same questions or seeds, 95%
  bootstrap interval (10,000 resamples, fixed seed). Below best only when the whole interval is below 0.

    uv run python experiments/compare.py
"""
import json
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
TABLES = HERE / "tables"
PAPER = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 12, "axes.linewidth": 0.8, "axes.grid": False}
BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#c9c9c4", "#1f1f1f", "#6b6b6b"


def adapter_runs():
    """The latest run of each training seed."""
    return list({f.name[14:]: f for f in sorted(RUNS.glob("*-adapter-v2-grpo-seed*"))}.values())


def series(name, file="series.csv"):
    return pd.read_csv(sorted(RUNS.glob(f"*-{name}"))[-1] / file)


def wilson(k, n, z=1.96):
    p = k / n
    c, h, d = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)), 1 + z * z / n
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def paired(a, b, reps=10_000):
    """mean(a - b) over paired items, with a 95% bootstrap interval."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(0).integers(len(diff), size=(reps, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
    return diff.mean(), lo, hi


def score(x, kind):
    """Absolute score and 95% interval, as fractions."""
    x = np.asarray(x, float)
    if kind == "questions":  # 0/1 per question (or the mean over seeds per question, pooled as counts)
        return x.mean(), *wilson(x.sum(), len(x))
    se = 1.96 * x.std(ddof=1) / sqrt(len(x))  # one score per seed
    return x.mean(), max(0.0, x.mean() - se), min(1.0, x.mean() + se)


def group(options, kind, lower_is_better=False, n_label=None, ceiling=None, pooled=None):
    """options: {label: values over the same items}. Adds score, interval and the call against the best option.
    ceiling: an option that is a yardstick, not a choice (the oracle); it is shown but never called best."""
    rows = [{"option": k, "x": np.asarray(v, float), "n": n_label or len(v), "digits": 0 if kind == "questions" else 1}
            for k, v in options.items()]
    for r in rows:
        r["mean"], r["lo"], r["hi"] = score(r["x"], kind)
        if pooled and r["option"] in pooled:  # x = mean over m seeds per question: interval over all m·n answers
            m = pooled[r["option"]]
            r["lo"], r["hi"] = wilson(round(r["x"].sum() * m), m * len(r["x"]))
    sign = -1 if lower_is_better else 1
    if len({tuple(r["x"]) for r in rows}) == 1:  # every option gave the same answers: nothing to rank
        for r in rows:
            r["call"] = "same answers"
        return rows
    best = max((r for r in rows if r["option"] != ceiling), key=lambda r: sign * r["mean"])
    for r in rows:
        if r is best or r["option"] == ceiling:
            r["call"] = "best" if r is best else "ceiling"
            continue
        _, _, hi = paired(sign * r["x"], sign * best["x"])
        r["call"] = "below best" if hi < 0 else "tied with best"
    return sorted(rows, key=lambda r: -sign * r["mean"])


def decisions():
    """{experiment number: its results table}. The text around each table is in EXPERIMENTS.md."""
    out = {}
    c = series("planner-calibration")
    cond = lambda k: c[c.condition == k].sort_values(["term", "question"]).success.values
    out[3] = dict(metric="Correct", groups=[("", group({
        "One case with the correct rule": cond("right"), "One correct and one incorrect rule": cond("mixed"),
        "No cases": cond("none"), "Cases about other terms": cond("other"), "Only an incorrect rule": cond("poison")}, "questions"))])

    e12, e9 = series("real-stream-approaches"), series("real-stream-30")
    ok = lambda df, m: df[df["mode"] == m].sort_values("step").reward.values
    out[4] = dict(metric="Correct", groups=[("", group({
        "All rules in the prompt": ok(e12, "glossary"), "Accumulated rules": ok(e12, "notes"),
        "Case memory, Memento update": ok(e12, "memento"), "Case memory, course update": ok(e9, "notebook")}, "questions"))])

    t = series("bench-test-fresh-seeds")
    by = lambda v: t[t.variant == v].sort_values("seed").late.values
    names = {"oracle": "Upper bound (knows the correct case)", "cosine": "Cosine similarity", "mlp-memento": "Cosine + MLP",
             "loop-replay": "Cosine + looped transformer", "mlp-replay": "Cosine + MLP, replay",
             "mlp-replay-explore": "Cosine + MLP, replay, exploration", "loop-only-replay": "Looped transformer only",
             "mlp-notebook": "MLP only, course update"}
    out[5] = dict(metric="Correct", n_head="Seeds",
                  groups=[("", group({names[k]: by(k) for k in names}, "seeds", n_label="40", ceiling=names["oracle"]))])

    ct = series("bench-case-text")
    # no seed column in this run's file: rows are in job order, seeds 0-39 within each group (Pool.map keeps order)
    cs = lambda e, k, m: ct[(ct.variant == "cosine") & (ct.e == e) & (ct.case_text == k)][m].values
    out[6] = dict(metric="Share", n_head="Seeds", groups=[
        (f"{label}, evaluator error rate {e:.0%}", group({k: cs(e, v, m) for k, v in {"Question + plan + feedback": "plan+feedback", "Question + plan": "plan"}.items()},
                                                        "seeds", lower_is_better=low, n_label="40"))
        for m, label, low in (("late", "Correct answers (higher is better)", False), ("poison_shown", "Prompts with an incorrect rule (lower is better)", True))
        for e in (0.1, 0.3)])

    b = series("adapter-v2-base")
    a = pd.concat([pd.read_csv(f / "eval.csv").assign(seed=f.name[-1]) for f in adapter_runs()])
    key = ["split", "rules", "memory", "question"]
    pair = b.merge(a.groupby(key).greedy.mean().rename("after").reset_index(), on=key)
    seeds, groups = a.seed.nunique(), []
    for label, (sp, kd, mem) in {"Test questions, rule in the prompt": ("test", "orig", "right"), "Changed rules, rule in the prompt": ("test", "changed", "right"),
                                 "New terms, rule in the prompt": ("test", "new", "right"), "Test questions, no cases": ("test", "orig", "none")}.items():
        g = pair[(pair.split == sp) & (pair.rules == kd) & (pair.memory == mem)]
        rows = group({"Trained": g.after.values, "Untrained": g.greedy.astype(float).values}, "questions", pooled={"Trained": seeds})
        groups.append((label, [r | {"n": f"{len(g)} × {seeds}" if r["option"] == "Trained" else str(len(g))} for r in rows]))
    out[7] = dict(metric="Correct", groups=groups)

    clean = lambda d: d[(d.split == "test") & (d.memory == "right")]
    pooled = lambda d, col: clean(d).assign(i=lambda x: x.groupby("seed").cumcount()).groupby("i")[col].mean().values
    late = series("async-sql", "eval.csv")
    base = series("sampler-mismatch", "base.csv")
    base = clean(base[base.decoding == "plain"])
    assert list(clean(a[a.seed == "1"]).question) == list(base.question), "options must answer the same questions"
    arms = {"sync": "Age 0", "old-sampler": "Age 0, default sampler", "lag2": "Age 2", "lag8-fix": "Age 8, corrected", "lag8": "Age 8"}
    options = {v: pooled(late[late.arm == k], "right") for k, v in arms.items()}
    options |= {"Trained in Experiment 7": pooled(a, "greedy"), "Untrained": base.right.values}
    runs = {v: late[late.arm == k].seed.nunique() for k, v in arms.items()} | {"Trained in Experiment 7": seeds, "Untrained": 1}
    out[8] = dict(metric="Correct", groups=[("", [r | {"n": f"{r['n']} × {runs[r['option']]}"} for r in group(options, "questions", pooled=runs)])])
    return out


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}"


CALL = {"best": "best", "tied with best": "tied with best", "below best": "below best", "same answers": "same result",
        "ceiling": "upper bound"}


def cells(d):
    """Table content as rows: ("head" | "group" | "row", [cells], bold?)."""
    out = [("head", ["Option", d["metric"], "95% interval", d.get("n_head", "n"), "Verdict"], True)]
    for name, rows in d["groups"]:
        if name:
            out.append(("group", [name], False))
        for r in rows:
            k = r["digits"]
            out.append(("best" if r["call"] == "best" else "row", [r["option"], f"{pct(r['mean'], k)}%", f"{pct(r['lo'], k)}–{pct(r['hi'], k)}%", str(r["n"]),
                                CALL[r["call"]]], False))
    return out


def table_png(rows, align, path, size=13):
    """Booktabs-style table (top, mid and bottom rules, no vertical lines) drawn with matplotlib in a LaTeX-like serif."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.textpath import TextToPath
    fonts = {w + st: FontProperties(family="STIXGeneral", size=size, weight=w, style=st)
             for w in ("normal", "bold") for st in ("normal", "italic")}
    width = lambda t, f: TextToPath().get_text_width_height_descent(t.replace("$", r"\$"), f, ismath=False)[0]
    ncol = len(align)
    colw = [max((width(c[i], fonts["bold" + "normal"]) for kind, c, _ in rows if kind != "group" and len(c) > i), default=0)
            for i in range(ncol)]
    gap, pad, line = 1.4 * size, 0.6 * size, 1.55 * size
    group_w = max((width(c[0], fonts["normalitalic"]) for kind, c, _ in rows if kind == "group"), default=0)
    W = max(sum(colw) + gap * (ncol - 1), group_w) + 2 * pad
    H = line * len(rows) + 2 * pad + 0.5 * size * sum(kind == "group" for kind, _, _ in rows)
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=200)
    fig.patch.set_facecolor("white")
    X = lambda pt: pt / W
    Y = lambda pt: 1 - pt / H
    rule = lambda y, lw: fig.add_artist(Line2D([X(pad * 0.5), X(W - pad * 0.5)], [Y(y), Y(y)], color=INK, lw=lw))
    xs, x = [], pad
    for w in colw:
        xs.append(x); x += w + gap
    y = pad
    rule(y, 1.1)
    for i, (kind, c, bold) in enumerate(rows):
        if kind == "group":
            if i > 1:
                rule(y + 0.15 * size, 0.5)
            y += 0.5 * size
            fig.text(X(pad), Y(y + line * 0.7), c[0], fontproperties=fonts["normalitalic"], color=INK)
            y += line
            continue
        if kind == "best":  # the highlighted row
            fig.add_artist(plt.Rectangle((X(pad * 0.5), Y(y + line)), X(W - pad), line / H, facecolor="#dcefe3", edgecolor="none", zorder=-1))
        for j, (t, al) in enumerate(zip(c, align)):
            f = fonts["bold" + "normal"] if kind in ("head", "best") or (bold and j in (1, ncol - 1)) else fonts["normalnormal"]
            if kind == "row" and t == "upper bound":
                f = fonts["normalitalic"]
            xpos = {"l": xs[j], "r": xs[j] + colw[j], "c": xs[j] + colw[j] / 2}[al]
            fig.text(X(xpos), Y(y + line * 0.7), t, fontproperties=f, color=INK, ha={"l": "left", "r": "right", "c": "center"}[al])
        y += line
        if kind == "head":
            rule(y + 0.1 * size, 0.6)
    rule(y + 0.25 * size, 1.1)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return round(W / 72 * 100)  # display width in px: half the 200-dpi image, so every table shows the same font size


def md_table(rows, align):
    """The same table as markdown text, for copying and screen readers."""
    head = rows[0][1]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join({"l": ":--", "r": "--:", "c": ":-:"}[a] for a in align) + "|"]
    for kind, c, bold in rows[1:]:
        c = [f"*{c[0]}*"] + [""] * (len(head) - 1) if kind == "group" else [f"**{t}**" if kind == "best" or bold and j in (1, len(c) - 1) else t
                                                                           for j, t in enumerate(c)]
        out.append("| " + " | ".join(c) + " |")
    return "\n".join(out)


def slug(heading):  # GitHub's anchor for a markdown heading
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def links(text, prefix=""):
    """[[8|words]] -> a link to Experiment 8 in EXPERIMENTS.md."""
    heads = {m.group(1): slug(m.group(0)[3:]) for m in re.finditer(r"^## Experiment (\d+)\..*$", (HERE / "EXPERIMENTS.md").read_text(), re.M)}
    return re.sub(r"\[\[(\d+)\|([^\]]+)\]\]", lambda m: f"[{m.group(2)}]({prefix}EXPERIMENTS.md#{heads[m.group(1)]})", text)


def fill(path, name, text):
    """Replaces what is between <!-- name --> and <!-- /name --> in a document."""
    doc, n = re.subn(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", lambda m: m.group(1) + text + "\n" + m.group(2), path.read_text(), flags=re.S)
    assert n == 1, f"{path.name}: marker {name} found {n} times"
    path.write_text(doc)


def picture(rows, align, name, alt, prefix=""):
    """A table as a booktabs image, with the same table as text below it."""
    plain = lambda c: re.sub(r"\[\[\d+\|(.*?)\]\]", r"\1", c)
    w = table_png([(k, [plain(t) for t in c], b) for k, c, b in rows], align, TABLES / f"{name}.png")
    return (f'<img src="{prefix}tables/{name}.png" alt="{alt}" width="{w}">\n\n<details><summary>Table as text</summary>\n\n'
            f"{links(md_table(rows, align), prefix)}\n\n</details>")


def cost_table():
    cost = pd.read_csv(HERE / "costs.csv")
    rows = [("head", ["Work", "Experiment", "Where", "Minutes", "US$"], True)]
    rows += [("row", [r.work, f"[[{r.experiment}|{r.experiment}]]", r.where, "–" if pd.isna(r.minutes) else f"{r.minutes:.0f}", "<0.01" if r.usd < 0.005 else f"{r.usd:.2f}"], False)
             for r in cost.itertuples()]
    return (f"Total: **US${cost.usd.sum():.2f}**, of which US${cost.usd[cost['where'] != 'OpenRouter API'].sum():.2f} is GPU time (job minutes × list price, failed jobs included).\n\n"
            + picture(rows, "lclrr", "cost", "Table: cost of each paid run"))


PAPERS = {"memento": "https://arxiv.org/abs/2508.16153", "areal": "https://arxiv.org/abs/2505.24298", "vcpo": "https://arxiv.org/abs/2602.17616",
          "scaling": "https://arxiv.org/abs/2607.01083"}


# Every approach, scored on one metric. (panel title, reference and evaluation set, [(name, experiment, option)]); the reference comes first.
TRIED = [
    ("Content of the prompt", [("No cases", 3, "No cases"), ("All rules in the prompt", 4, "All rules in the prompt"),
                               ("One case with the correct rule", 3, "One case with the correct rule"),
                               ("One correct and one incorrect rule", 3, "One correct and one incorrect rule"), ("Accumulated rules", 4, "Accumulated rules"),
                               ("Case memory, Memento update", 4, "Case memory, Memento update"), ("Case memory, course update", 4, "Case memory, course update"),
                               ("Cases about other terms", 3, "Cases about other terms"), ("Only an incorrect rule", 3, "Only an incorrect rule")]),
    ("Selection of the cases (simulation)", [(n, 5, n) for n in ("Cosine similarity", "Cosine + MLP", "Cosine + looped transformer", "Cosine + MLP, replay",
                                                                  "Cosine + MLP, replay, exploration", "Looped transformer only", "MLP only, course update")]),
    ("Training of the harness adapter (GRPO)", [("Untrained", 8, "Untrained"), ("Sample age 0", 8, "Age 0"), ("Sample age 2", 8, "Age 2"),
                                            ("Sample age 8, corrected", 8, "Age 8, corrected"), ("Sample age 0, 150 steps", 7, "Trained in Experiment 7"),
                                            ("Sample age 8", 8, "Age 8")]),
]


def approaches(val):
    """The results figure (bars with 95% intervals) and the table with every approach."""
    groups = []
    for title, items in TRIED:
        rows = [(name, exp, val[8 if exp == 7 else exp, o]) for name, exp, o in items]
        groups.append((title, rows[:1] + sorted(rows[1:], key=lambda r: -r[2]["mean"])))
    best = lambda rows: max(range(len(rows)), key=lambda y: rows[y][2]["mean"])  # first on a tie: TRIED lists the simplest first
    with plt.rc_context(PAPER):
        fig, axes = plt.subplots(3, 1, figsize=(8, 8.6), height_ratios=[len(g[1]) + 0.6 for g in groups], sharex=True)
        for k, (ax, (title, rows)) in enumerate(zip(axes, groups)):
            m = np.array([100 * r["mean"] for _, _, r in rows])
            err = np.array([[100 * (r["mean"] - r["lo"]), 100 * (r["hi"] - r["mean"])] for _, _, r in rows]).T.clip(0)
            ax.xaxis.grid(True, color="#d9d9d9", lw=0.6)
            ax.set_axisbelow(True)
            bars = ax.barh(range(len(rows)), m, height=0.6, color="#9ecae1", edgecolor="black", lw=0.7)
            bars[best(rows)].set_facecolor("#08519c")
            ax.errorbar(m, range(len(rows)), xerr=err, fmt="none", ecolor="black", elinewidth=1, capsize=3)
            ax.axvline(m[0], color="#b2182b", ls="--", lw=1.1)
            ax.set_yticks(range(len(rows)), [r[0] for r in rows])
            ax.set_ylim(len(rows) - 0.4, -0.6)
            ax.set_xlim(0, 103)
            ax.tick_params(direction="in", top=True, right=False, left=False)
            ax.set_title(f"({'abc'[k]}) {title}", loc="left", fontsize=12.5)
        axes[-1].set_xlabel("Correct answers (%)")
        axes[-1].set_xticks(range(0, 101, 20))
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(fc="#08519c", ec="black", lw=0.7, label="best"), Patch(fc="#9ecae1", ec="black", lw=0.7, label="other approaches"),
                            Line2D([], [], color="#b2182b", ls="--", lw=1.1, label="reference"),
                            Line2D([], [], color="black", lw=1, marker="|", ms=7, label="95% interval")], loc="lower center", ncol=4, frameon=False, fontsize=11)
        fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=1.2)
        fig.savefig(HERE / "results.png", dpi=200, facecolor="white")
        plt.close(fig)
    out = [("head", ["Approach", "Correct", "Difference", "Evaluated on", "Experiment"], True)]
    for title, rows in groups:
        out.append(("group", [title], False))
        for y, (name, exp, r) in enumerate(rows):
            d = round(100 * r["mean"]) - round(100 * rows[0][2]["mean"])
            gap = "reference" if y == 0 else "0" if d == 0 else f"{d:+d}".replace("-", "−")
            n = str(r["n"])
            n = f"{n} seeds" if exp == 5 else f"{n} questions" if "×" not in n else n.replace(" × 1", "").replace(" ×", " questions ×") + ("" if n.endswith("× 1") else " seeds")
            out.append(("best" if y == best(rows) else "row", [name, f"{100 * r['mean']:.0f}%", gap, n if "questions" in n or "seeds" in n else f"{n} questions", f"[[{exp}|{exp}]]"], False))
    return picture(out, "lrrlc", "approaches", "Table: every approach, its share of correct answers and the difference from the reference; the best of each group is highlighted", "experiments/")


def training_figure():
    """Experiment 7: training reward and validation accuracy against the step, mean and range of the seeds."""
    with plt.rc_context(PAPER):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
        for ax, file, col, label in ((axes[0], "series.csv", "reward", "(a) Training questions"), (axes[1], "val.csv", "val_greedy", "(b) Validation questions")):
            m = pd.concat([pd.read_csv(f / file).set_index("step")[col] for f in adapter_runs()], axis=1) * 100
            m = m.rolling(10, min_periods=1).mean() if col == "reward" else m
            ax.fill_between(m.index, m.min(axis=1), m.max(axis=1), color="#9ecae1", alpha=0.6, lw=0, label="range of the 3 seeds")
            ax.plot(m.index, m.mean(axis=1), color="#08519c", lw=1.6, marker="o" if col != "reward" else None, ms=4, label="mean")
            ax.set_title(label, loc="left", fontsize=12.5)
            ax.set_xlabel("Training step")
            ax.set_ylim(0, 103)
            ax.set_xlim(0, 152)
            ax.grid(True, color="#d9d9d9", lw=0.6)
            ax.tick_params(direction="in", top=True, right=True)
        axes[0].set_ylabel("Correct (%)")
        axes[1].legend(loc="lower right", frameon=False, fontsize=11)
        fig.tight_layout()
        fig.savefig(HERE / "training.png", dpi=200, facecolor="white")
        plt.close(fig)


def prompts_page():
    """experiments/PROMPTS.md: the exact prompts, copied from the code that sends them."""
    import adapter
    nb = json.loads((HERE.parent / "memento_hr.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    planner, executor = (re.search(rf"^{n} = \'\'\'(.*?)\'\'\'", code, re.S | re.M).group(1) for n in ("PLANNER", "EXECUTOR"))
    checker = re.search(r'^TERM_QUESTION = (.*?\}\}\})', code, re.S | re.M).group(1)
    system, user = (m["content"].replace(adapter.SCHEMA, "…35 columns with their types…") for m in adapter.prompt(adapter.items("test", "new")[0], "right"))
    return f"""# The prompts

Written by `compare.py` from the code that sends them. `{{schema}}` is the list of the table's 35 columns; `{{cases}}` holds the past cases.

## The agent ([memento_hr.ipynb](../memento_hr.ipynb))

**Planner** (Gemini 3.1 Flash Lite). The user message is the question.

```text
{planner}
```

**Executor** (same model). The user message is the question and the plan.

```text
{executor}
```

**Evaluator** (Jev, a classification model). It only identifies the term. The code then compares the count with the count of the correct rule.

```python
{checker}
```

## Content of `{{cases}}` in each approach

| Approach | Experiment | Content |
|:--|:-:|:--|
| No cases | 3 | `No past cases.` |
| One case with the correct rule | 3 | a failed case about the same term, whose feedback quotes the correct rule, and a correct case about another term |
| Only an incorrect rule | 3 | a case about the same term with an incorrect rule marked "Correct", and a correct case about another term |
| One correct and one incorrect rule | 3 | both cases about the same term described above |
| Cases about other terms | 3 | two correct cases about other terms |
| All rules in the prompt | 4 | the three definitions, no cases |
| Accumulated rules | 4 | every rule the evaluator has quoted so far |
| Case memory | 4 | the 2 cases with the highest score |

## The small model (Experiments 7 and 8)

One prompt replaces the planner and the executor. This is a test prompt about a term absent from training.

```text
[system]
{system}

[user]
{user}
```
"""


def index(ds, prefix=""):
    """One row per experiment: question, result, and what the literature reports."""
    val = {(i, r["option"]): r for i, d in ds.items() for _, rows in d["groups"] for r in rows}
    p = lambda i, o: f"{100 * val[i, o]['mean']:.0f}%"
    bad = {r["option"]: f"{100 * r['mean']:.0f}%" for r in ds[6]["groups"][-1][1]}
    link = lambda k, words: f"[{words}]({PAPERS[k]})"
    rows = [
        ("Does the agent pass the test in the brief?", "First attempt 144 (incorrect), second attempt 30 (correct)", "–"),
        ("Does the evaluator identify the correct term?", "36 of 36 questions", "–"),
        ("What must the prompt contain?", f"The correct rule: {p(3, 'One case with the correct rule')}. Without it: {p(3, 'No cases')}", "–"),
        ("How should the rules reach the prompt?", f"All rules in the prompt {p(4, 'All rules in the prompt')}; case memory {p(4, 'Case memory, Memento update')}",
         f"{link('memento', 'Memento')}: case memory adds 4.7 to 9.6 points"),
        ("Which method should select the cases?", f"Cosine similarity {p(5, 'Cosine similarity')}; best Q-network {p(5, 'Cosine + MLP')}",
         f"{link('memento', 'Memento')}: a learned selector adds 0.6 to 1.0 points"),
        ("Which text should represent a case?", f"With the feedback included, prompts with an incorrect rule fall from {bad['Question + plan']} to {bad['Question + plan + feedback']}", "–"),
        ("Does a harness adapter improve a small model?", f"From {p(8, 'Untrained')} to {p(8, 'Trained in Experiment 7')}", "–"),
        ("Can training use samples from older weights?", f"Age 2: {p(8, 'Age 2')}. Age 8: {p(8, 'Age 8')}, or {p(8, 'Age 8, corrected')} with a correction",
         f"{link('areal', 'AReaL')}: little loss up to age 8, with a correction"),
    ]
    return links("| # | Question | Result | In the literature |\n|:-:|:--|:--|:--|\n" + "\n".join(
        f"| [[{i}|{i}]] | {q} | {a} | {b} |" for i, (q, a, b) in enumerate(rows, 1)), prefix)


def story(ds):
    """The results section of the project README."""
    val = {(i, r["option"]): r for i, d in ds.items() for _, rows in d["groups"] for r in rows}
    p = lambda i, o: f"{100 * val[i, o]['mean']:.0f}%"
    link = lambda k, words: f"[{words}]({PAPERS[k]})"
    return links(f"""{index(ds, "experiments/")}

Each number links to the experiment: its method, hyperparameters, commands and full results. *Points* are percentage points: from 21% to 100% is +79 points.

### Comparison of all approaches

Every approach is scored on one metric, the **percentage of questions answered correctly**. Each group has a **reference**, its starting point. The best approach of each group is highlighted; when several tie, the simplest one is.

![Bar chart with 95% intervals: percentage of correct answers of every approach in three groups](experiments/results.png)

{approaches(val)}

Compare approaches inside a group only, because each group uses its own questions.

### Content of the prompt ([[3|Experiment 3]], [[4|Experiment 4]])

The model answers correctly only when the prompt contains the correct rule: {p(3, "One case with the correct rule")} with it, {p(3, "No cases")} without it. It also copies an incorrect rule.

**Best:** write all the rules in the prompt ({p(4, "All rules in the prompt")}). This requires that the rules are already written down and fit in the prompt. If they are not written down, accumulating the rules quoted by the evaluator reaches {p(4, "Accumulated rules")}, and case memory {p(4, "Case memory, Memento update")}.

### Selection of the cases ([[5|Experiment 5]], [[6|Experiment 6]])

When the memory holds more cases than the prompt shows, a method must select them. We compared the similarity of the texts with neural networks trained to predict which case helps (Q-networks).

**Best:** cosine similarity ({p(5, "Cosine similarity")}), which needs no training. No Q-network scored higher. {link("memento", "Memento")} also reports a small gain from learning, 0.6 to 1.0 points.

### Training of the harness adapter ([[7|Experiment 7]], [[8|Experiment 8]])

The [harness adapter](https://huggingface.co/blog/qwen4-harness-adapters) is a set of additional weights inside Qwen 0.5B, the model that writes the SQL. It is trained inside the *harness*, the program that builds the prompt, runs the SQL and checks the count. This model replaces the planner and the executor:

<img src="docs/exp/adapter.png" alt="(a) The agent: prompt, planner, executor, check. (b) The small model with the adapter replaces the planner and the executor; the reward updates only the adapter. (c) In each linear layer the adapter adds the product of two small matrices to the output of the original matrix" width="820">

Before training the model is correct in {p(8, "Untrained")} of the questions: in 16 of its 19 errors it copies the incorrect plan of the case instead of the rule in the feedback. We trained the adapter with reinforcement learning (GRPO), rewarding correct answers. With it, the model reached {p(8, "Trained in Experiment 7")}, including rules and terms absent from training.

Training is faster when one GPU generates samples while another updates the weights (asynchronous training). The samples then come from older weights. Their **age** is the number of updates made since those weights.

<img src="docs/exp/age.png" alt="Synchronous training: each version learns from its own samples. Asynchronous training: version 3 learns from samples of version 1, so the sample age is 2" width="760">

**Best:** samples from the current weights, age 0 ({p(8, "Age 0")}). Age 2 loses nothing ({p(8, "Age 2")}). Age 8 falls to {p(8, "Age 8")}, and a correction that reduces the weight of outdated samples restores {p(8, "Age 8, corrected")} (2 seeds only).

One test question, *¿Cuántos empleados entran en la categoría estrella en ascenso?*, answered by each model:

| Model | Filter in its SQL | Correct |
|:--|:--|:-:|
| Untrained | `PerformanceRating = 4 AND YearsSinceLastPromotion <= 1` | no |
| Trained, age 0 | `YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = 'No'` | yes |
| Trained, age 8 | `YearsAtCompany <= 2 AND JobInvolvement = 'Star'` | no |
| Trained, age 8, corrected | `YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = 'No'` | yes |

The literature shows the same pattern, with larger models and other tasks. {link("areal", "AReaL")} trains well up to age 8 with a correction; without it, at age 4, its MATH500 score falls from 89.5 to 66.9. {link("vcpo", "Stable Asynchrony")} reports that limiting the weight of each sample is not enough at age 12. {link("scaling", "Scaling Laws for Collapse")} finds that the highest stable learning rate is inversely proportional to the age.""", "experiments/")


def check():
    lo, hi = wilson(12, 12)
    assert 0.75 < lo < 0.77 and abs(hi - 1) < 1e-9
    assert paired([1, 1, 0], [1, 1, 0])[0] == 0
    assert [r["call"] for r in group({"a": [1, 1, 1, 1, 1, 1], "b": [0, 0, 0, 0, 0, 0]}, "questions")] == ["best", "below best"]
    assert [r["call"] for r in group({"a": [0.1] * 5, "b": [0.5] * 5}, "seeds", lower_is_better=True)] == ["best", "below best"]
    assert {r["call"] for r in group({"a": [0, 0], "b": [0, 0]}, "questions")} == {"same answers"}
    assert [r["call"] for r in group({"o": [1.0] * 5, "a": [0.5] * 5}, "seeds", ceiling="o")] == ["ceiling", "best"]
    assert slug("Experiment 5. Selecting the cases") == "experiment-5-selecting-the-cases"
    assert pct(0.5) == "50" and pct(0.9625, 1) == "96.2"
    assert md_table([("head", ["a", "b"], True), ("group", ["g"], False), ("row", ["x", "1%"], True)], "lr").count("\n") == 3


if __name__ == "__main__":
    check()
    TABLES.mkdir(exist_ok=True)
    ds, root = decisions(), HERE.parent / "README.md"
    for i, d in ds.items():
        fill(HERE / "EXPERIMENTS.md", f"table {i}", picture(cells(d), "lrcrl", f"experiment-{i}", f"Table: results of Experiment {i}"))
    fill(HERE / "README.md", "index", index(ds))
    fill(HERE / "README.md", "cost", cost_table())
    fill(root, "results", story(ds))
    training_figure()
    (HERE / "PROMPTS.md").write_text(prompts_page())
    from track import REGISTRY, render
    render([json.loads(l) for l in REGISTRY.read_text().splitlines()])
    print("tables and figures rebuilt")
