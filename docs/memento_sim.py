"""Stock-and-flow sim of the Reto V Memento loop (synthetic embeddings, toy planner).
Policies: A cosine, B notebook Q (trains on the NEW case), C Memento credit (trains on RETRIEVED cases), D cosine + C-style Q.
Q-net = the notebook's QNetwork (concat -> 512 ReLU -> sigmoid, BCE, Adam lr 0.01, 1 step/episode), dim 64 not 1536.
Guesses (not measured): p_follow=0.95 when a same-term case is in context, p_guess=0.10 without it.
"""
import sys, random, torch, torch.nn as nn

D, K, P_FOLLOW, P_GUESS = 64, 2, 0.95, 0.10
TERMS = ["flight_risk", "rising_star", "stagnant_role"]

class QNet(nn.Module):
    def __init__(s): super().__init__(); s.f = nn.Sequential(nn.Linear(2 * D, 512), nn.ReLU(), nn.Linear(512, 1), nn.Sigmoid())
    def forward(s, q, c): return s.f(torch.cat([q, c], -1)).squeeze(-1)

def world(seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda: torch.nn.functional.normalize(torch.randn(D, generator=g), dim=0)
    return {"hr": r(), "ok": r(), "bad": r(), **{t: r() for t in TERMS}}, g

def run(policy, schedule, seed, eval_noise=0.0):
    w, g = world(seed); rng = random.Random(seed); torch.manual_seed(seed)
    net = QNet(); opt = torch.optim.Adam(net.parameters(), lr=0.01); bce = nn.BCELoss()
    bank, out = [], []  # bank = the stock: (case_emb, term, rule_ok)
    norm = lambda v: torch.nn.functional.normalize(v, dim=0)
    for term in schedule:
        q = norm(w["hr"] + w[term] + 0.06 * torch.randn(D, generator=g))
        if bank:
            C = torch.stack([c for c, _, _ in bank])
            with torch.no_grad():
                s = C @ q if policy == "A" else net(q.expand_as(C), C) + (C @ q if policy == "D" else 0)
            idx = s.topk(min(K, len(bank))).indices.tolist()
        else:
            idx = []
        got = [bank[i] for i in idx]
        same = [ok for _, t, ok in got if t == term]
        if any(same) and not all(same): p = 0.5           # right rule and a poisoned case both in context
        elif any(same): p = P_FOLLOW
        elif same: p = 0.0                               # only poisoned same-term cases: follows the wrong rule
        else: p = P_GUESS
        right = rng.random() < p
        reward = float(right) if rng.random() >= eval_noise else float(not right)  # evaluator error flips it
        # rule_ok: a failed case still carries the right rule in its FEEDBACK unless the evaluator was wrong
        rule_ok = right if reward == 1.0 else (not right or rng.random() < 0.5)
        case = norm(q + 0.6 * (w["ok"] if reward else w["bad"]))
        bank.append((case, term, rule_ok))
        pairs = [(q, case)] if policy == "B" else [(q, bank[i][0]) for i in idx] if policy in "CD" else []
        if pairs:
            opt.zero_grad()
            qs, cs = torch.stack([a for a, _ in pairs]), torch.stack([b for _, b in pairs])
            bce(net(qs, cs), torch.full((len(pairs),), reward)).backward(); opt.step()
        out.append(right)
    return out

def mean(xs): return sum(xs) / len(xs)

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print(f"seeds={N} K={K} (guesses: p_follow={P_FOLLOW}, p_guess={P_GUESS})\n")
    print("1) PDF test: empty bank, 'rising_star' twice  -> success run1, run2")
    for pol in "ABCD":
        r = [run(pol, ["rising_star"] * 2, s) for s in range(N)]
        print(f"   {pol}: run1={mean([x[0] for x in r]):.2f} run2={mean([x[1] for x in r]):.2f}")
    print("\n2) Warm bank (FR,FR,SR,SR) then rising_star twice -> success run2")
    sched = ["flight_risk"] * 2 + ["stagnant_role"] * 2 + ["rising_star"] * 2
    for pol in "ABCD":
        r = [run(pol, sched, s) for s in range(N)]
        print(f"   {pol}: run1={mean([x[4] for x in r]):.2f} run2={mean([x[5] for x in r]):.2f}")
    print("\n3) Stream of 40 random questions -> success, episodes 1-10 vs 31-40")
    for pol in "ABCD":
        r = [run(pol, [random.Random(1000 + s).choice(TERMS) for _ in range(40)], s) for s in range(N)]
        print(f"   {pol}: early={mean([mean(x[:10]) for x in r]):.2f} late={mean([mean(x[30:]) for x in r]):.2f}")
    print("\n4) Evaluator error rate vs late success (policy A)")
    for e in (0.0, 0.1, 0.2, 0.3):
        r = [run("A", [random.Random(1000 + s).choice(TERMS) for _ in range(40)], s, e) for s in range(N)]
        print(f"   err={e:.1f}: late={mean([mean(x[30:]) for x in r]):.2f}")
