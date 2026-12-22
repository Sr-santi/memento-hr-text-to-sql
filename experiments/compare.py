"""Results tables: one per decision. Every option gets an absolute score on one scale (% right, 0-100), measured on the
same questions (or seeds) as its competitors, with a 95% interval. The last column says whether the option is the
best, tied with the best, or below it. Writes experiments/results.md (shown in both READMEs; each table is a
booktabs-style image in experiments/tables/, with a text copy below it) and experiments/compare.png.

- Real-LLM and adapter results: % of questions right; 95% Wilson interval.
- Simulated results: % right per seed, mean over seeds; 95% interval = mean ± 1.96 standard errors.
- "Tied with best" or "below best": paired difference with the best option, over the same questions or seeds, with a
  95% bootstrap interval (10,000 resamples, fixed seed). Below best only when the whole interval is below 0.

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
BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#c9c9c4", "#1f1f1f", "#6b6b6b"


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
    out = []

    e12 = series("real-stream-approaches")
    e9 = series("real-stream-30")
    ok = lambda df, m: df[df["mode"] == m].sort_values("step").reward.values
    out.append(dict(
        title="How should the planner get the glossary?", short="Glossary in prompt (or notes)",
        setup="Real LLM, the same 30-question stream for every option, exact evaluator. "
              "Source: [[E9|course rule vs Memento]] and [[E12|four ways on the same stream]].",
        metric="Right",
        groups=[("", group({"Full glossary in the prompt": ok(e12, "glossary"), "Lessons notes in the prompt": ok(e12, "notes"),
                            "Memento retrieval": ok(e12, "memento"), "Course rule (notebook credit)": ok(e9, "notebook")}, "questions"))],
        note="The glossary in the prompt needs the glossary written down beforehand; notes and Memento learn it from the "
             "evaluator. Notes won 2 questions Memento missed and lost none: too few to separate them. Memento scored 25/30 "
             "in both runs on this stream."))

    t = series("bench-test-fresh-seeds")
    by = lambda v: t[t.variant == v].sort_values("seed").late.values
    names = {"oracle": "Oracle (knows the right case)", "cosine": "Cosine similarity (no training)",
             "mlp-memento": "Cosine + MLP Q-network", "loop-replay": "Cosine + looped transformer Q",
             "mlp-replay": "MLP Q + replay", "mlp-replay-explore": "MLP Q + replay + exploration",
             "loop-only-replay": "Looped transformer Q alone", "mlp-notebook": "Course rule (notebook credit)"}
    out.append(dict(
        title="Which retriever should pick the cases shown?", short="Cosine similarity",
        setup="Simulated stream of 60 questions, evaluator wrong 30% of the time, 40 test seeds (1000-1039) no setting "
              "was tuned on, same random draws for every option. Score = questions 41-60 right, mean over seeds. "
              "Source: [[E17|retrievers on fresh test seeds]].",
        metric="Right, q. 41-60", n_head="Seeds",
        groups=[("", group({names[k]: by(k) for k in names}, "seeds", n_label="40", ceiling=names["oracle"]))],
        note="The oracle is the ceiling, not an option: it knows which case is right. Every learned Q-network is at best "
             "tied with plain cosine; [[E7|the first comparison]] (seeds 0-39) agrees."))

    c = series("planner-calibration")
    cond = lambda k: c[c.condition == k].sort_values(["term", "question"]).success.values
    out.append(dict(
        title="What does the planner need to see in memory?", short="The right rule",
        setup="Real LLM, the same 18 questions under each condition. Source: [[E4|planner calibration]].",
        metric="Right",
        groups=[("", group({"The right rule": cond("right"), "Right rule + a wrong (poisoned) rule": cond("mixed"),
                            "Nothing": cond("none"), "Cases about other terms": cond("other"),
                            "Only a wrong (poisoned) rule": cond("poison")}, "questions"))],
        note="Only the right rule helps, so the retriever's one job is to surface it."))

    b = series("adapter-v2-base")
    a = pd.concat([pd.read_csv(f / "eval.csv") for f in sorted(RUNS.glob("*-adapter-v2-grpo-seed*"))])
    key = ["split", "rules", "memory", "question"]
    pair = b.merge(a.groupby(key).greedy.mean().rename("after").reset_index(), on=key)
    groups = []
    for label, (sp, kd, mem) in {"Test, rule shown in memory": ("test", "orig", "right"),
                                 "Test, changed rule shown": ("test", "changed", "right"),
                                 "Test, new term shown": ("test", "new", "right"),
                                 "Test, no memory": ("test", "orig", "none")}.items():
        g = pair[(pair.split == sp) & (pair.rules == kd) & (pair.memory == mem)]
        rows = group({"Adapter (3 seeds pooled)": g.after.values, "Base model": g.greedy.astype(float).values}, "questions",
                     pooled={"Adapter (3 seeds pooled)": 3})
        for r in rows:
            r["n"] = f"{len(g)} × 3" if r["option"].startswith("Adapter") else str(len(g))
        groups.append((label, rows))
    out.append(dict(
        title="Does a GRPO-trained LoRA adapter help a small model?", short="Yes, with memory",
        setup="Qwen2.5-Coder-0.5B, greedy SQL, test questions never trained on; validation picked the checkpoint. "
              "Source: [[E18|base model]] and [[E19|adapter, 3 seeds]].",
        metric="Right", groups=groups,
        note="The adapter copies whatever rule memory shows, even changed thresholds and terms it never saw. "
             "Without memory both score 0."))

    ct = series("bench-case-text")
    # no seed column in this run's file: rows are in job order, seeds 0-39 within each group (Pool.map keeps order)
    cs = lambda e, k, m: ct[(ct.variant == "cosine") & (ct.e == e) & (ct.case_text == k)][m].values
    groups = []
    for e in (0.1, 0.3):
        groups.append((f"Evaluator wrong {e:.0%} · questions 41-60 right (higher is better)",
                       group({"Question + plan + feedback": cs(e, "plan+feedback", "late"), "Question + plan": cs(e, "plan", "late")},
                             "seeds", n_label="40")))
        groups.append((f"Evaluator wrong {e:.0%} · shown a wrong rule (lower is better)",
                       group({"Question + plan + feedback": cs(e, "plan+feedback", "poison_shown"), "Question + plan": cs(e, "plan", "poison_shown")},
                             "seeds", lower_is_better=True, n_label="40")))
    out.append(dict(
        title="What text should a case's embedding hold?", short="Question + plan + feedback",
        setup="Simulated, cosine retriever, the same 40 seeds for both texts. Source: [[E8|feedback in the case text]].",
        metric="Share", n_head="Seeds", groups=groups,
        note="Adding the evaluator's feedback halves the questions shown a wrong rule. The gain in questions right is "
             "clear at 10% evaluator error and within noise at 30%."))
    clean = lambda d: d[(d.split == "test") & (d.memory == "right")]
    pooled = lambda d, col: clean(d).assign(i=lambda x: x.groupby("seed").cumcount()).groupby("i")[col].mean().values
    late = series("async-sql", "eval.csv")
    arms = {"sync": "Fresh samples", "old-sampler": "Fresh samples, old sampler settings", "lag2": "2 steps late",
            "lag8": "8 steps late", "lag8-fix": "8 steps late, corrected"}
    e19 = pd.concat([pd.read_csv(f / "eval.csv").assign(seed=f.name[-1]) for f in sorted(RUNS.glob("*-adapter-v2-grpo-seed*"))])
    base = series("sampler-mismatch", "base.csv")
    base = clean(base[base.decoding == "plain"])
    options = {v: pooled(late[late.arm == k], "right") for k, v in arms.items()}
    options |= {"Earlier adapter (150 steps, T4)": pooled(e19, "greedy"), "Untrained model": base.right.values}
    assert list(clean(e19[e19.seed == "1"]).question) == list(base.question), "options must answer the same questions"
    rows = group(options, "questions", pooled=dict.fromkeys(set(options) - {"Untrained model"}, 3))
    out.append(dict(
        title="Can the adapter train on late samples (async RL)?", short="Yes, up to 2 steps late",
        setup="0.5B model, 40 GRPO steps, the same start and questions for every option. Late = the samples were written by the weights "
              "of N steps ago, as happens when one GPU writes and another trains. Score: the 24 test questions with a rule in memory. "
              "Source: [[E21|late samples]], [[E19|the earlier adapter]] and [[E20|the sampler check]].",
        metric="Right", groups=[("", [r | {"n": f"{r['n']} × 3" if r["option"] != "Untrained model" else r["n"]} for r in rows])],
        note="2 steps late ends as good as fresh, but learns more slowly. At 8 steps late training breaks; the correction saves 2 of 3 seeds. "
             "Fresh samples stay the default: late samples never scored higher."))
    return out


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}"


CALL = {"best": "best", "tied with best": "tied with best", "below best": "below best", "same answers": "same answers",
        "ceiling": "ceiling"}


def cells(d):
    """Table content as rows: ("head" | "group" | "row", [cells], bold?)."""
    out = [("head", ["Option", d["metric"], "95% interval", d.get("n_head", "n"), "Verdict"], True)]
    for name, rows in d["groups"]:
        if name:
            out.append(("group", [name], False))
        for r in rows:
            k = r["digits"]
            out.append(("row", [r["option"], f"{pct(r['mean'], k)}%", f"{pct(r['lo'], k)}–{pct(r['hi'], k)}%", str(r["n"]),
                                CALL[r["call"]]], r["call"] == "best"))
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
        for j, (t, al) in enumerate(zip(c, align)):
            f = fonts["bold" + "normal"] if kind == "head" or (bold and j in (1, ncol - 1)) else fonts["normalnormal"]
            if kind == "row" and t == "ceiling":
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
        c = [f"*{c[0]}*"] + [""] * (len(head) - 1) if kind == "group" else [f"**{t}**" if bold and j in (1, len(c) - 1) else t
                                                                           for j, t in enumerate(c)]
        out.append("| " + " | ".join(c) + " |")
    return "\n".join(out)


def slug(heading):  # GitHub's anchor for a markdown heading
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def links(text, prefix):
    """[[E9|words]] -> [words](EXPERIMENTS.md#<that run's section>): readable names, the run number only in the link."""
    heads = {m.group(1): slug(m.group(0)[3:]) for m in re.finditer(r"^## (E\d+) ·.*$", (HERE / "EXPERIMENTS.md").read_text(), re.M)}
    return re.sub(r"\[\[(E\d+)\|([^\]]+)\]\]", lambda m: f"[{m.group(2)}]({prefix}EXPERIMENTS.md#{heads[m.group(1)]})", text)


def markdown(ds, prefix=""):
    """prefix: path from the README to this folder ("" for experiments/README.md, "experiments/" for the project one)."""
    TABLES.mkdir(exist_ok=True)
    summary = [("head", ["#", "Decision", "Better option"], True)] + [("row", [str(i), d["title"], d["short"]], False)
                                                                    for i, d in enumerate(ds, 1)]
    sw = table_png(summary, "lll", TABLES / "summary.png")
    root = "../" if prefix == "" else ""
    lines = ["## How we measure",
             "",
             "**Task.** A Spanish question about an HR glossary term (*¿Cuántos empleados son estrellas en ascenso?*) → "
             "the agent writes SQL → DuckDB returns a count.",
             "",
             f'<img src="{root}docs/process.png" alt="One question through the agent: retriever, planner, executor, evaluator, '
             f'reward, case bank, Q-network" width="720">',
             "",
             "**Right answer.** Each term has a glossary rule; its SQL count on the HR CSV is the truth "
             "(Flight Risk 6, Rising Star 30, Stagnant Role 181). An answer is right only if its count is exactly that.",
             "",
             "**Score.** The % of questions answered right. Every table uses this one scale.",
             "",
             "**Three ways we ran the agent:**",
             "",
             "| Setup | What answers | Questions scored | Repeats | Cost |",
             "|:--|:--|:--|:--|:--|",
             "| Real LLM | the notebook's planner and executor (gemini-3.1-flash-lite) | a stream of 30 questions, the same "
             "order for every option; or 18 fixed questions |  1 run | US$0.02–0.03 per run |",
             "| Simulation | real embeddings, a planner that succeeds at the rates [[E4|measured with the real LLM]], an "
             "evaluator wrong 0–30% of the time | questions 41–60 of a 60-question stream | 40 seeds | free |",
             "| Small model | Qwen2.5-Coder-0.5B writing the SQL, before and after LoRA + GRPO training (cloud T4 or A10G) | 6 test "
             "questions, 6 with changed rules, 12 about new terms | 3 seeds | US$0.08 per seed and option |",
             "",
             "**Fair comparison.** Inside a table, every option answers the same questions (or runs the same seeds). "
             "Settings are chosen on separate data: learning rates on tuning seeds 0–19, the adapter's checkpoint on "
             "validation questions. Test questions and seeds are scored once.",
             "",
             "**Deciding.** Each score has a 95% interval (Wilson for questions, mean ± 1.96 standard errors for seeds). "
             "*Best* = highest score. *Tied with best*: compared question by question (or seed by seed) with the best "
             "option, the 95% interval of the difference includes 0. *Below best*: it does not. *Ceiling*: a yardstick "
             "that knows the answer, not an option.",
             "",
             f"Details, splits per run and proofs: [EXPERIMENTS.md]({prefix}EXPERIMENTS.md) → *How we test* and *Formal results*.",
             "",
             "## Results: which option was better",
             "",
             "Generated by `experiments/compare.py` from the saved runs. *n* = questions.",
             "",
             f'<img src="{prefix}tables/summary.png" alt="Summary: the better option for each decision" width="{sw}">',
             "",
             f"![Absolute scores with 95% intervals for every option]({prefix}compare.png)", ""]
    for i, d in enumerate(ds, 1):
        rows = cells(d)
        w = table_png(rows, "lrcrl", TABLES / f"decision-{i}.png")
        lines += [f"### {i}. {d['title']}", "", links(d["setup"], prefix), "",
                  f'<img src="{prefix}tables/decision-{i}.png" alt="Table: {d["title"]}" width="{w}">', "",
                  links(d["note"], prefix), "", "<details><summary>Table as text</summary>", "", md_table(rows, "lrcrl"), "", "</details>", ""]
    cost = pd.read_csv(HERE / "costs.csv")
    rows = [("head", ["Experiment", "Where", "Minutes", "US$"], True)]
    for day, g in cost.groupby("date", sort=False):
        rows.append(("group", [day], False))
        rows += [("row", [r.experiment, r.where, "–" if pd.isna(r.minutes) else f"{r.minutes:.0f}", "<0.01" if r.usd < 0.005 else f"{r.usd:.2f}"], False)
                 for r in g.itertuples()]
    w = table_png(rows, "llrr", TABLES / "cost.png")
    lines += ["## What it cost", "",
              f"**US${cost.usd.sum():.2f} in total**, of which US${cost.usd[cost['where'] != 'OpenRouter API'].sum():.2f} is cloud GPU and the rest model calls. "
              "Simulations and local runs are free. GPU cost = job minutes × list price, "
              "failed jobs included.", "",
              f'<img src="{prefix}tables/cost.png" alt="Table: cost of each paid experiment" width="{w}">', "",
              "<details><summary>Table as text</summary>", "", md_table(rows, "llrr"), "", "</details>", ""]
    return links("\n".join(lines), prefix)


def plot(ds):
    blocks = [(i, d, name, rows) for i, d in enumerate(ds, 1) for name, rows in d["groups"]]
    sizes = [len(rows) + 1.2 for _, _, _, rows in blocks]
    fig, axes = plt.subplots(len(blocks), 1, figsize=(9, 1.0 + 0.34 * sum(sizes)), height_ratios=sizes, sharex=True)
    shown = set()
    for ax, (i, d, name, rows) in zip(axes, blocks):
        y = list(range(len(rows)))[::-1]
        for yi, r in zip(y, rows):
            c = BLUE if r["call"] in ("best", "tied with best", "same answers") else INK if r["call"] == "ceiling" else GREY
            ax.plot([r["lo"], r["hi"]], [yi, yi], color=c, lw=2.5, solid_capstyle="round")
            ax.plot(r["mean"], yi, "o", color=c, ms=8, mec="white", mew=1.5)
            ax.text(1.02, yi, f"{100 * r['mean']:.0f}%", va="center", fontsize=8.5, color=INK, transform=ax.get_yaxis_transform())
        ax.set_yticks(y, [r["option"] for r in rows], fontsize=8.5)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(0, 1)
        head = f"{i}. {d['title']}" if i not in shown else ""
        shown.add(i)
        ax.set_title("\n".join(t for t in (head, f"   {name}" if name else "") if t), loc="left", fontsize=9.5)
        ax.grid(axis="y", visible=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    axes[-1].set_xlabel("absolute score with 95% interval (blue = best or tied with best, grey = below best, black = ceiling)")
    fig.tight_layout()
    fig.savefig(HERE / "compare.png", dpi=130)
    plt.close(fig)


def check():
    lo, hi = wilson(12, 12)
    assert 0.75 < lo < 0.77 and abs(hi - 1) < 1e-9
    assert paired([1, 1, 0], [1, 1, 0])[0] == 0
    assert [r["call"] for r in group({"a": [1, 1, 1, 1, 1, 1], "b": [0, 0, 0, 0, 0, 0]}, "questions")] == ["best", "below best"]
    assert [r["call"] for r in group({"a": [0.1] * 5, "b": [0.5] * 5}, "seeds", lower_is_better=True)] == ["best", "below best"]
    assert {r["call"] for r in group({"a": [0, 0], "b": [0, 0]}, "questions")} == {"same answers"}
    assert [r["call"] for r in group({"o": [1.0] * 5, "a": [0.5] * 5}, "seeds", ceiling="o")] == ["ceiling", "best"]
    assert slug("E9 · real-stream-30 (2026-12-17, real LLM)") == "e9--real-stream-30-2026-12-17-real-llm"
    assert pct(0.5) == "50" and pct(0.9625, 1) == "96.2"
    assert md_table([("head", ["a", "b"], True), ("group", ["g"], False), ("row", ["x", "1%"], True)], "lr").count("\n") == 3


if __name__ == "__main__":
    check()
    ds = decisions()
    md = markdown(ds)
    (HERE / "results.md").write_text(md + "\n")
    plot(ds)
    readme = HERE.parent / "README.md"
    block = "<!-- results:start -->\n" + markdown(ds, "experiments/") + "\n<!-- results:end -->"
    readme.write_text(re.sub(r"<!-- results:start -->.*<!-- results:end -->", lambda _: block, readme.read_text(), flags=re.S))
    from track import REGISTRY, render
    render([json.loads(l) for l in REGISTRY.read_text().splitlines()])
    print(md)
