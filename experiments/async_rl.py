"""Sync vs async GRPO for the harness adapter, and what off-policy samples do to it.

Off-policy = the samples came from a different policy than the one being updated. Two ways to get there, both measured:
  sampler  the generator does not sample from pi. adapter.py passes only temperature=1.0, so generate() silently kept the
           model's defaults (top_p 0.8, top_k 20, repetition_penalty 1.05) while the loss assumed plain pi.
  lag      the generator holds older weights (async RL). Simulated exactly: a batch trained at step t was sampled
           with the LoRA weights of step t - lag, as if it had waited in a rollout queue.
Correction ("fix"), per sample i with w_i = min(pi_now(y_i) / pi_gen(y_i), 2):
  multiply its advantage by w_i, and multiply the learning rate by ESS/N, ESS = (sum w)^2 / sum w^2
  (truncated importance sampling + the ESS idea of arXiv 2602.17616). The learning rate, not the gradient: Adam
  divides the gradient's scale away.

    python experiments/async_rl.py base                      # untrained model, default vs plain decoding
    python experiments/async_rl.py sweep SEED STEPS [ARM ...]  # needs a GPU: hf_job.py async sweep ...
Results go to $ASYNC_OUT as CSV; async_report.py logs them in the register.
"""
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import adapter

OUT = Path(os.environ.get("ASYNC_OUT", Path(__file__).parent / "runs" / "_async"))
B, G, LR, RHO = 4, 8, 1e-4, 2.0  # 4 questions x 8 samples per step; RHO caps the importance weight
PLAIN = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
DEFAULT = dict(do_sample=True, temperature=1.0)  # what adapter.py did: the model's generation_config fills in the rest
ARMS = {"old-sampler": (DEFAULT, 0, False), "sync": (PLAIN, 0, False), "lag2": (PLAIN, 2, False),
        "lag8": (PLAIN, 8, False), "lag8-fix": (PLAIN, 8, True)}


SETS = [("val", "orig", "right"), ("test", "orig", "right"), ("test", "changed", "right"), ("test", "new", "right"), ("test", "orig", "none")]
MAX_NEW = 96


def reward(text, it):
    return float(adapter.answer(text) == adapter.truth(it["rule"]))


def load(device, lora_seed=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(adapter.MODEL, padding_side="left")
    if lora_seed is not None:
        torch.manual_seed(lora_seed)
    model = AutoModelForCausalLM.from_pretrained(adapter.MODEL, dtype=torch.float32).to(device)
    if lora_seed is not None:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"))
    return model.eval(), tok


def lora(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def snap(model, device=None):
    return {n: p.detach().to(device or p.device, copy=True) for n, p in lora(model).items()}


@torch.no_grad()
def put(model, weights):
    for n, p in lora(model).items():
        p.copy_(weights[n])


def encode(tok, its, memory, device):
    return tok([tok.apply_chat_template(adapter.prompt(i, memory), tokenize=False, add_generation_prompt=True) for i in its],
               return_tensors="pt", padding=True).to(device)


def answer_mask(comp, eos):
    is_eos = (comp == eos).int()
    return ((is_eos.cumsum(1) - is_eos) == 0).float()  # up to and including the first end token


@torch.no_grad()
def rollout(model, tok, its, sampler):
    """G samples per item, with the log-probability the generator really used for each token (after its filters)."""
    model.eval()
    enc = encode(tok, [i for i in its for _ in range(G)], "right", model.device)
    out = model.generate(**enc, max_new_tokens=MAX_NEW, **sampler, pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id, output_scores=True, return_dict_in_generate=True)
    comp = out.sequences[:, enc["input_ids"].shape[1]:]
    logp = torch.stack([torch.log_softmax(s.float(), -1).gather(-1, comp[:, t, None]).squeeze(-1) for t, s in enumerate(out.scores)], 1)
    mask = answer_mask(comp, tok.eos_token_id)
    texts = tok.batch_decode(comp * mask.long() + tok.pad_token_id * (1 - mask.long()), skip_special_tokens=True)
    r = torch.tensor([reward(t, i) for t, i in zip(texts, [i for i in its for _ in range(G)])])
    return dict(seq=out.sequences, prompt_mask=enc["attention_mask"], mask=mask, logp_gen=torch.nan_to_num(logp, neginf=0.0) * mask, reward=r)


def logp_now(model, b, rows):
    seq, m, n = b["seq"][rows], b["mask"][rows], b["mask"].shape[1]
    att = torch.cat([b["prompt_mask"][rows], m.long()], 1)
    pos = (att.cumsum(1) - 1).clamp(min=0)
    logits = model(seq, attention_mask=att, position_ids=pos, logits_to_keep=n + 1).logits[:, :-1].float()
    return torch.log_softmax(logits, -1).gather(-1, seq[:, -n:, None]).squeeze(-1) * m


def update(model, opt, b, fix):
    """One GRPO step on B groups. Groups with equal rewards have zero advantage and are skipped, as in adapter.py."""
    r = b["reward"].view(-1, G)
    adv = (r - r.mean(1, keepdim=True)).to(model.device)
    live = [g for g in range(len(r)) if adv[g].abs().sum() > 0]
    with torch.no_grad():
        lp = torch.cat([logp_now(model, b, slice(g * G, g * G + G)) for g in range(len(r))])
    diff = (lp - b["logp_gen"]).sum(1)  # log pi_now(y) - log pi_gen(y), whole answer
    raw = diff.exp()
    w = raw.clamp(max=RHO)
    ess = (w.sum() ** 2 / (w ** 2).sum() / len(w)).item()
    if live:
        for grp in opt.param_groups:
            grp["lr"] = LR * (ess if fix else 1.0)
        opt.zero_grad()
        for h in [2 * g + k for g in live for k in (0, 1)]:  # half a group at a time: memory
            s = slice(h * G // 2, h * G // 2 + G // 2)
            a = adv.flatten()[s] * (w[s] if fix else 1.0)
            (-(a * logp_now(model, b, s).sum(1)).sum() / (len(r) * G * b["mask"].shape[1])).backward()
        opt.step()
    return dict(reward=r.mean().item(), groups_live=len(live), kl=-diff.mean().item(), ess=ess, w_max=raw.max().item(),
                drift=diff.abs().mean().item())


@torch.no_grad()
def evaluate(model, tok, sets=SETS, decode=None, bs=24):
    """Greedy answers. decode = extra generate() settings; the default switches the repetition penalty off."""
    model.eval()
    rows = []
    for split, kind, mem in sets:
        its = adapter.items(split, kind)
        for k in range(0, len(its), bs):
            enc = encode(tok, its[k:k + bs], mem, model.device)
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id, **(dict(repetition_penalty=1.0) if decode is None else decode))
            for it, t in zip(its[k:k + bs], tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                rows.append(dict(split=split, rules=kind, memory=mem, term=it["term"], question=it["q"], right=reward(t, it),
                                 answer=t[:300]))
    return pd.DataFrame(rows)


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)


def base():
    out = []
    model, tok = load(adapter.DEVICE)
    for name, dec in (("model defaults", {}), ("plain", None)):
        out.append(evaluate(model, tok, decode=dec).assign(env="sql", decoding=name))
        print(name, out[-1].groupby(["split", "rules", "memory"], sort=False).right.mean().round(3).to_dict(), flush=True)
    torch.manual_seed(0)
    its = random.Random(0).sample(adapter.items("train"), 8)
    for name, smp in (("model defaults", DEFAULT), ("plain", PLAIN)):  # same weights on both sides: any gap is the sampler's
        b = rollout(model, tok, its, smp)
        with torch.no_grad():
            d = (torch.cat([logp_now(model, b, slice(g * G, g * G + G)) for g in range(len(its))]) - b["logp_gen"]).sum(1)
        print("sampler mismatch", name, f"mean |log ratio| {d.abs().mean():.4f}, max {d.abs().max():.4f}, sampled right {b['reward'].mean():.3f}", flush=True)
        save(pd.DataFrame({"log_ratio": d.cpu(), "reward": b["reward"]}), f"mismatch-sql-{name.replace(' ', '-')}")
    save(pd.concat(out), "base")


def sweep(seed, steps, arms):
    model, tok = load(adapter.DEVICE, lora_seed=seed)
    start, logs, evs, tag = snap(model), [], [], "-".join(["sql", *arms, f"seed{seed}"])
    for arm in arms or ARMS:
        sampler, lag, fix = ARMS[arm]
        put(model, start)  # every arm: same LoRA init, same question order, same torch seed
        opt = torch.optim.AdamW(lora(model).values(), lr=LR)
        rng, data, old = random.Random(seed), adapter.items("train"), deque([start] * (lag + 1), maxlen=lag + 1)
        torch.manual_seed(1000 + seed)
        for step in range(1, steps + 1):
            t0 = time.perf_counter()
            its = [rng.choice(data) for _ in range(B)]
            now = snap(model)
            old.append(now)          # old[0] = the weights of `lag` steps ago
            put(model, old[0])
            b = rollout(model, tok, its, sampler)
            put(model, now)
            t1 = time.perf_counter()
            m = update(model, opt, b, fix)
            logs.append(dict(env="sql", arm=arm, seed=seed, step=step, gen_s=t1 - t0, train_s=time.perf_counter() - t1, **m))
            if step % 10 == 0:
                v = evaluate(model, tok, SETS[:1]).right.mean()
                logs[-1]["val"] = v
                print(arm, seed, step, {k: round(x, 3) for k, x in m.items()}, "val", round(v, 3), flush=True)
        evs.append(evaluate(model, tok).assign(env="sql", arm=arm, seed=seed))  # last step, no checkpoint picking
        print(arm, seed, evs[-1].groupby(["split", "rules", "memory"], sort=False).right.mean().round(3).to_dict(), flush=True)
        save(pd.DataFrame(logs), f"train-{tag}")
        save(pd.concat(evs), f"eval-{tag}")
        if arm in ("sync", "lag8-fix"):
            model.save_pretrained(OUT / f"lora-sql-{arm}-seed{seed}")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "base":
        base()
    elif cmd == "sweep":
        sweep(int(a[0]), int(a[1]), a[2:])
