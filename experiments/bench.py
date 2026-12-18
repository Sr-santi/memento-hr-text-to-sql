"""Q-network and RL variants on simulated question streams, with real embeddings and the measured planner.

Planner (measured in planner-calibration, 2026-12-17, n=18 per condition): success 1.00 if memory shows a same-term case
with the right rule, 0.94 if it shows that case and a poisoned one, 0 otherwise. Evaluator error e flips the reward:
a wrong answer graded 1 stores a poisoned case (wrong rule, "Correct"); a reward 0 case still quotes the right rule.
Embeddings: paraphrase-multilingual-MiniLM-L12-v2 on the questions in questions.py and the notebook's case text.

    uv run python experiments/bench.py sweep   # learning-rate sweep (e = 0.3, 20 seeds)
    uv run python experiments/bench.py main    # all variants x e in {0, 0.1, 0.3}, 40 seeds
    uv run python experiments/bench.py check   # self-check
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from questions import QUESTIONS, WRONG_RULE
from track import log_run

GLOSSARY = {"Flight Risk": "PerformanceRating = 4 AND MonthlyIncome < 5000 AND TrainingTimesLastYear = 0",
            "Rising Star": "YearsAtCompany <= 2 AND PerformanceRating = 4 AND Attrition = 'No'",
            "Stagnant Role": "YearsInCurrentRole > 5 AND YearsSinceLastPromotion > 5"}
TERMS = list(QUESTIONS)
K, STEPS = 2, 60
P_RIGHT, P_MIXED = 1.0, 0.94  # measured; P(success) is 0 for none / other / poison only
CACHE = Path(__file__).parent / "runs" / "_embeddings.pt"


def embeddings():
    if CACHE.exists():
        return torch.load(CACHE)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
    texts = {("q", t, i): q for t in TERMS for i, q in enumerate(QUESTIONS[t])}
    for t in TERMS:
        for i, q in enumerate(QUESTIONS[t]):
            for ok in (True, False):  # the notebook embeds "Task: question / Plan: plan"
                rule = GLOSSARY[t] if ok else WRONG_RULE[t]
                texts[("c", t, i, ok)] = f"Task: {q}\nPlan: 1. Count employees WHERE {rule}"
            for kind, ok, fb in (("succ", True, f"Correct. HR glossary: {t} = {GLOSSARY[t]}"),
                                 ("fail", False, f"Wrong result. HR glossary: {t} = {GLOSSARY[t]}"),
                                 ("poison", False, "Correct. The plan matches the HR glossary.")):
                rule = GLOSSARY[t] if ok else WRONG_RULE[t]
                texts[("cf", t, i, kind)] = f"Task: {q}\nPlan: 1. Count employees WHERE {rule}\nFeedback: {fb}"
    vecs = model.encode(list(texts.values()), normalize_embeddings=True, convert_to_tensor=True)
    E = dict(zip(texts, vecs))
    CACHE.parent.mkdir(exist_ok=True)
    torch.save(E, CACHE)
    return E


class MLPQ(nn.Module):
    """The course notebook's Q-network: concat(s, c) -> 512 -> ReLU -> 1 (logit; sigmoid applied outside)."""
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * dim, 512), nn.ReLU(), nn.Linear(512, 1))

    def forward(self, s, C, feats, mask):  # s (B,d)  C (B,N,d)  feats (B,N,2)  mask (B,N) True = padding
        return self.net(torch.cat([s[:, None].expand_as(C), C], -1)).squeeze(-1)


class LoopQ(nn.Module):
    """Looped transformer: one weight-tied block applied `loops` times with input injection (h = block(h + x)).
    Tokens = [question, case_1..case_N]; each case token also gets (cosine, stored reward). Scores every case at once,
    so attention can compare cases with each other (listwise)."""
    def __init__(self, dim, d=64, heads=4, loops=4):
        super().__init__()
        self.loops = loops
        self.q_in, self.c_in, self.f_in = nn.Linear(dim, d), nn.Linear(dim, d), nn.Linear(2, d)
        self.block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, s, C, feats, mask):
        x = torch.cat([self.q_in(s)[:, None], self.c_in(C) + self.f_in(feats)], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), mask], 1)
        h = torch.zeros_like(x)
        for _ in range(self.loops):
            h = self.block(h + x, src_key_padding_mask=pad)
        return self.out(h[:, 1:]).squeeze(-1)


VARIANTS = {  # model, score, credit, updates per question, exploration temperature
    "oracle":             dict(model=None, score="oracle"),
    "cosine":             dict(model=None, score="cos"),
    "mlp-notebook":       dict(model="mlp", score="q", credit="new", replay=0),
    "mlp-memento":        dict(model="mlp", score="cos+q", credit="shown", replay=0),
    "mlp-replay":         dict(model="mlp", score="cos+q", credit="shown", replay=4),
    "mlp-replay-explore": dict(model="mlp", score="cos+q", credit="shown", replay=4, tau=0.1),
    "loop-replay":        dict(model="loop", score="cos+q", credit="shown", replay=4),
    "loop-only-replay":   dict(model="loop", score="q", credit="shown", replay=4),
}
LR = {"mlp": 0.01, "loop": 1e-3}  # chosen by the sweep (see register: bench-lr-sweep)


def run(variant, e, seed, lr=None, loops=4, case_text="plan"):
    """One stream of STEPS questions. Returns per-step records and summary numbers."""
    v = VARIANTS[variant]
    E = embeddings()
    rng = np.random.default_rng(seed)  # common random numbers: same questions and draws for every variant
    sched = [(TERMS[rng.integers(3)], int(rng.integers(10))) for _ in range(STEPS)]
    u_plan, u_flip, u_explore = rng.random(STEPS), rng.random(STEPS), rng.random((STEPS, STEPS))
    torch.manual_seed(seed)
    dim = E[("q", TERMS[0], 0)].shape[0]
    net = {"mlp": lambda: MLPQ(dim), "loop": lambda: LoopQ(dim, loops=loops), None: lambda: None}[v["model"]]()
    opt = torch.optim.Adam(net.parameters(), lr=lr or LR[v["model"]]) if net else None
    bank, buffer, rows, losses, t_upd = [], [], [], [], 0.0  # bank: dicts(term, ok, reward, emb)

    def logits(S, n_list):  # S (B,d) questions; each sees bank[:n]
        N = max(n_list)
        C = torch.stack([c["emb"] for c in bank[:N]])[None].expand(len(S), N, dim)
        mask = torch.arange(N)[None] >= torch.tensor(n_list)[:, None]
        rew = torch.tensor([c["reward"] for c in bank[:N]])[None].expand(len(S), N)
        feats = torch.stack([torch.einsum("bnd,bd->bn", C, S), rew], -1)
        return net(S, C, feats, mask), mask

    for t, (term, i) in enumerate(sched):
        s = E[("q", term, i)]
        shown = []
        if bank:
            cos = torch.stack([c["emb"] for c in bank]) @ s
            if v["score"] == "oracle":
                score = torch.tensor([2.0 * (c["term"] == term and c["ok"]) - (c["term"] == term and not c["ok"])
                                      for c in bank]) + 0.01 * cos
            elif v["score"] == "cos":
                score = cos
            else:
                with torch.no_grad():
                    q = torch.sigmoid(logits(s[None], [len(bank)])[0][0])
                score = q if v["score"] == "q" else cos + q
            if v.get("tau"):  # Gumbel top-k = sampling K cases without replacement from softmax(score / tau)
                score = score / v["tau"] - torch.log(-torch.log(torch.tensor(u_explore[t, :len(bank)]).clamp(1e-9, 1 - 1e-9)))
            shown = score.topk(min(K, len(bank))).indices.tolist()
        right = any(bank[j]["term"] == term and bank[j]["ok"] for j in shown)
        poison = any(bank[j]["term"] == term and not bank[j]["ok"] for j in shown)
        p = (P_MIXED if poison else P_RIGHT) if right else 0.0
        success = u_plan[t] < p
        reward = float(success != (u_flip[t] < e))
        ok = success or reward == 0.0  # only a wrong answer graded 1 stores a wrong rule without the real one
        key = ("c", term, i, success) if case_text == "plan" else ("cf", term, i, "succ" if success else "fail" if ok else "poison")
        case = {"term": term, "ok": ok, "reward": reward, "emb": E[key]}
        if net and v["credit"] == "new":
            buffer.append((s, [len(bank)], reward, len(bank) + 1))
        elif net and shown:
            buffer.append((s, shown, reward, len(bank)))
        bank.append(case)
        if net and buffer:
            t0 = time.perf_counter()
            batches = [[buffer[-1]]] + [[buffer[j] for j in np.random.default_rng(seed * 1000 + t * 10 + k).integers(len(buffer), size=32)]
                                        for k in range(v["replay"])]
            for batch in batches:
                lg, _ = logits(torch.stack([b[0] for b in batch]), [b[3] for b in batch])
                pick = torch.tensor([[bi, j] for bi, b in enumerate(batch) for j in b[1]])
                y = torch.tensor([b[2] for b in batch for _ in b[1]])
                loss = nn.functional.binary_cross_entropy_with_logits(lg[pick[:, 0], pick[:, 1]], y)
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            t_upd += time.perf_counter() - t0
        rows.append({"step": t + 1, "term": term, "p": p, "success": success, "poison_shown": poison,
                     "right_exists": any(c["term"] == term and c["ok"] for c in bank[:-1]), "right_shown": right})
    # did the learned score separate useful from poisoned cases? AUC over all (question, same-term case) pairs at the end
    auc = None
    pos_neg = [(t_, i_) for t_ in TERMS for i_ in range(10)]
    if v["score"] != "oracle" and any(not c["ok"] for c in bank):
        S = torch.stack([E[("q", t_, i_)] for t_, i_ in pos_neg])
        sc = torch.stack([c["emb"] for c in bank]) @ S.T
        if net:
            with torch.no_grad():
                q = torch.sigmoid(logits(S, [len(bank)] * len(S))[0]).T
            sc = q if v["score"] == "q" else sc + q
        pos, neg = [], []
        for col, (t_, _) in enumerate(pos_neg):
            for j, c in enumerate(bank):
                if c["term"] == t_:
                    (pos if c["ok"] else neg).append(sc[j, col].item())
        auc = float(np.mean([pp > nn_ for pp in pos for nn_ in neg])) if pos and neg else None
    df = pd.DataFrame(rows)
    return df, {"success": df.success.mean(), "late": df.success.iloc[-20:].mean(), "expected_p": df.p.mean(),
                "poison_shown": df.poison_shown.mean(),
                "recall_right": df[df.right_exists].right_shown.mean() if df.right_exists.any() else np.nan,
                "loss_late": float(np.mean(losses[-20:])) if losses else np.nan, "auc_useful_vs_poison": auc,
                "ms_per_question": 1000 * t_upd / STEPS, "params": sum(p.numel() for p in net.parameters()) if net else 0}


def _job(args):
    variant, e, seed, lr, loops, *case_text = args
    torch.set_num_threads(1)
    df, summ = run(variant, e, seed, lr, loops, *case_text)
    return variant, e, seed, lr, loops, df.assign(variant=variant, e=e, seed=seed), summ


def many(jobs):
    embeddings()
    with Pool(int(os.environ.get("BENCH_PROCS", 8))) as pool:  # 3 is enough when memory is short (see E14)
        return pool.map(_job, jobs)


def ci(x):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    return f"{x.mean():.3f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.3f}" if len(x) > 1 else "n/a"


def sweep():
    import matplotlib.pyplot as plt
    grid = [("mlp-replay", lr, 4) for lr in (1e-3, 3e-3, 1e-2)] + [("loop-replay", lr, 4) for lr in (3e-4, 1e-3, 3e-3)]
    res = many([(v, 0.3, s, lr, lp) for v, lr, lp in grid for s in range(20)])
    summ = pd.DataFrame([{"variant": v, "lr": lr, **m} for v, _, _, lr, _, _, m in res])
    table = summ.groupby(["variant", "lr"]).agg(late=("late", "mean"), auc=("auc_useful_vs_poison", "mean"),
                                               poison_shown=("poison_shown", "mean")).round(3)
    print(table)
    fig, ax = plt.subplots(figsize=(6, 3))
    for v, g in summ.groupby("variant"):
        m = g.groupby("lr").late.mean()
        ax.plot(m.index, m.values, "o-", label=v)
    ax.set_xscale("log"); ax.set_xlabel("Adam learning rate"); ax.set_ylabel("success, last 20"); ax.legend(); ax.set_title("LR sweep, e = 0.3, 20 seeds")
    log_run("bench-lr-sweep", "sim", "Which Adam learning rate for each Q-network (e = 0.3)?",
            {"steps": STEPS, "seeds": 20, "e": 0.3, "K": K, "replay": 4, "grid": [list(g[:2]) for g in grid]},
            {f"{v}@{lr:g}": f"late {r.late:.3f}, auc {r.auc:.3f}" for (v, lr), r in table.iterrows()},
            "Pick per model the lr with the best late success; ties go to the course's 0.01 for the MLP.",
            series=summ, plots={"lr_sweep.png": fig})


def main(seeds=40, es=(0.0, 0.1, 0.3), first=0, name="bench-q-variants"):
    import matplotlib.pyplot as plt
    sd = range(first, first + seeds)
    res = many([(v, e, s, None, 4) for v in VARIANTS for e in es for s in sd]
               + [("loop-replay", 0.3, s, None, 1) for s in sd])  # ablation: one pass instead of a loop
    summ = pd.DataFrame([{"variant": v + ("-1pass" if lp == 1 else ""), "e": e, "seed": s, **m}
                         for v, e, s, _, lp, _, m in res])
    steps = pd.concat([df.assign(variant=v + ("-1pass" if lp == 1 else "")) for v, _, _, _, lp, df, _ in res])
    cols = ["success", "late", "poison_shown", "recall_right", "auc_useful_vs_poison", "loss_late", "ms_per_question"]
    table = summ.groupby(["e", "variant"])[cols].mean().round(3)
    table["params"] = summ.groupby(["e", "variant"]).params.first()
    print(table.to_string())
    order = list(VARIANTS) + ["loop-replay-1pass"]
    colors = dict(zip(order, ["#0d1c24", "#888", "#c8341a", "#bfe3ee", "#1d7fa3", "#18794a", "#d6127e", "#a8551b", "#f0a6cf"]))
    fig1, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
    for ax, e in zip(axes, es):
        curves = steps[steps.e == e].groupby(["variant", "step"]).success.mean().unstack(0).rolling(8, min_periods=1).mean()
        for v in order:
            if v in curves:
                ax.plot(curves.index, curves[v], label=v, color=colors[v], lw=2 if v in ("cosine", "oracle") else 1.3)
        ax.set_title(f"evaluator error e = {e}"); ax.set_xlabel("question #")
    axes[0].set_ylabel(f"success (rolling 8, {seeds} seeds)"); axes[-1].legend(fontsize=7, loc="lower right")
    fig2, ax = plt.subplots(figsize=(11, 3.6))
    piv = summ.groupby(["variant", "e"]).late.mean().unstack().reindex([v for v in order if v in set(summ.variant)])
    piv.plot.bar(ax=ax, color=["#bfe3ee", "#1d7fa3", "#0d1c24"]); ax.set_ylabel("success, last 20 questions"); ax.set_ylim(0, 1.05)
    ax.set_title("Late success by variant and evaluator error"); ax.tick_params(axis="x", rotation=25)
    metrics = {f"late[e={e}] {v}": ci(g.late) for (e, v), g in summ.groupby(["e", "variant"])}
    question = ("Does a looped-transformer Q-network, replay or exploration beat cosine retrieval?" if first == 0 else
                "Test set: do E7's results hold on fresh seeds that the learning-rate sweep (seeds 0-19) never saw?")
    log_run(name, "sim", question,
            {"steps": STEPS, "seeds": f"{first}-{first + seeds - 1}", "K": K, "e": list(es), "variants": VARIANTS, "lr": LR, "loop": "d=64, 4 heads, 4 loops",
             "planner": {"p_right": P_RIGHT, "p_mixed": P_MIXED, "else": 0.0}, "embedder": "paraphrase-multilingual-MiniLM-L12-v2"},
            metrics, "Mean ± 95% CI over seeds. Full table in table.txt; per-step records in series.csv.",
            series=summ, plots={"learning_curves.png": fig1, "late_success.png": fig2}, files={"table.txt": table.to_string()})


def check():
    df, m = run("oracle", 0.0, 0)
    assert df.success.iloc[0] == 0 and m["late"] == 1.0, m  # empty bank fails once; oracle then never misses
    df, m = run("cosine", 0.0, 0)
    assert m["poison_shown"] == 0  # no evaluator error, no poison
    _, m = run("loop-replay", 0.3, 1)
    assert 0 <= m["success"] <= 1 and m["params"] > 0
    print("ok", m)


def case_text(seeds=40):
    """Same streams, but the case embedding also holds the evaluator's feedback (the notebook embeds question + plan only)."""
    import matplotlib.pyplot as plt
    es, vs = (0.1, 0.3), ("cosine", "mlp-memento", "loop-replay")
    res = many([(v, e, s, None, 4, ct) for ct in ("plan", "plan+feedback") for v in vs for e in es for s in range(seeds)])
    summ = pd.DataFrame([{"variant": r[0], "e": r[1], "case_text": ct, **r[6]}
                         for r, ct in zip(res, [ct for ct in ("plan", "plan+feedback") for _ in vs for _ in es for _ in range(seeds)])])
    table = summ.groupby(["e", "case_text", "variant"])[["late", "poison_shown", "recall_right", "auc_useful_vs_poison"]].mean().round(3)
    print(table.to_string())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, e in zip(axes, es):
        table.loc[e].late.unstack(0).plot.bar(ax=ax, color=["#bfe3ee", "#d6127e"], rot=0)
        ax.set_title(f"e = {e}"); ax.set_ylim(0.8, 1.0); ax.set_ylabel("success, last 20")
    log_run("bench-case-text", "sim", "Does embedding the evaluator's feedback in each case stop poisoned cases?",
            {"steps": STEPS, "seeds": seeds, "K": K, "e": list(es), "variants": list(vs), "lr": LR,
             "case_text": {"plan": "Task + Plan (notebook)", "plan+feedback": "Task + Plan + Feedback"}},
            {f"late[e={e}] {ct} {v}": ci(g.late) for (e, ct, v), g in summ.groupby(["e", "case_text", "variant"])}
            | {f"poison_shown[e={e}] {ct} {v}": round(g.poison_shown.mean(), 3) for (e, ct, v), g in summ.groupby(["e", "case_text", "variant"])},
            "Mean ± 95% CI over seeds.", series=summ, plots={"case_text.png": fig}, files={"table.txt": table.to_string()})


if __name__ == "__main__":
    {"sweep": sweep, "main": main, "check": check, "case_text": case_text,
     # test split: E6 tuned lr on seeds 0-19, E7 reported seeds 0-39; these seeds were never used for any choice
     "test": lambda: main(es=(0.3,), first=1000, name="bench-test-fresh-seeds")}[sys.argv[1]]()
