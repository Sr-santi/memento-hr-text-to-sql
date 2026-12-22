"""Experiment register: every run gets a folder in runs/ and a line in registry.jsonl; the table of runs in README.md is rebuilt from it.

    from track import log_run
    log_run("q-arch", kind="sim", question="...", config={...}, metrics={...}, notes="...", series=df, plots={"x.png": fig})
"""
import json
import os
import platform
import re
import subprocess
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
RUNS, REGISTRY = HERE / "runs", HERE / "registry.jsonl"


def log_run(name, kind, question, config, metrics, notes="", series=None, plots=None, files=None, when=None):
    """kind: real (LLM calls), sim (simulated planner), unit (one-off check). Returns the run folder."""
    when = when or datetime.now().strftime("%Y-%m-%d %H:%M")
    run_id = f"{when[:10].replace('-', '')}-{when[11:].replace(':', '')}-{name}"
    folder = RUNS / run_id
    folder.mkdir(parents=True, exist_ok=True)
    commit = os.environ.get("GIT_COMMIT") or subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    entry = {"id": run_id, "date": when, "name": name, "kind": kind, "question": question, "config": config,
             "metrics": metrics, "notes": notes, "git": commit or "uncommitted", "python": platform.python_version()}
    (folder / "run.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False, default=str))
    if series is not None:
        series.to_csv(folder / "series.csv", index=False)
    for fname, fig in (plots or {}).items():
        fig.savefig(folder / fname, dpi=130, bbox_inches="tight")
    for fname, text in (files or {}).items():
        (folder / fname).write_text(text)
    lines = [json.loads(l) for l in REGISTRY.read_text().splitlines()] if REGISTRY.exists() else []
    lines = [l for l in lines if l["id"] != run_id] + [entry]  # re-logging the same id replaces it
    REGISTRY.write_text("".join(json.dumps(l, ensure_ascii=False, default=str) + "\n" for l in lines))
    render(lines)
    return folder


# run name -> (experiment in EXPERIMENTS.md, purpose)
RUNS_OF = {
    "notebook-pdf-and-warm-bank": (1, "Result"), "jev-accuracy": (2, "Result"),
    "planner-calibration": (3, "Result"), "planner-pass-at-k": (3, "96 samples without cases"),
    "real-stream-30": (4, "Memento update and course update"), "real-stream-approaches": (4, "All rules, accumulated rules, case memory"),
    "toy-sim-policies": (5, "Preliminary: first simulation, assumed success rates"), "one-adam-step": (5, "Preliminary: effect of one gradient step"),
    "bench-lr-sweep": (5, "Learning-rate selection, seeds 0–19"), "bench-q-variants": (5, "Preliminary comparison, seeds 0–39"),
    "bench-test-fresh-seeds": (5, "Result, seeds 1000–1039"), "bench-case-text": (6, "Result"),
    "adapter-base-model": (7, "Preliminary: untrained model"), "adapter-trl-attempt": (7, "Preliminary: training on the laptop, not finished"),
    "adapter-grpo-right-crash": (7, "Preliminary: training on the laptop, computer restarted"),
    "adapter-grpo-right": (7, "Preliminary: training, test set not independent"), "adapter-v2-base": (7, "Result: untrained model"),
    **{f"adapter-v2-grpo-seed{i}": (7, f"Result: training, seed {i}") for i in (1, 2, 3)},
    "sampler-mismatch": (8, "Sampler check"), "async-sql": (8, "Result"),
}


def render(lines):
    """Rewrites the table of runs in README.md."""
    of = lambda l: RUNS_OF.get(l["name"], ("–", l["question"]))
    rows = [f"| {of(l)[0]} | {of(l)[1]} | [{l['id']}](runs/{l['id']}/) |" for l in sorted(lines, key=lambda l: (str(of(l)[0]), l["date"]))]
    path = HERE / "README.md"
    path.write_text(re.sub(r"(<!-- runs -->\n).*?(<!-- /runs -->)", lambda m: m.group(1) + "| Experiment | Content | Folder |\n|:-:|:--|:--|\n" + "\n".join(rows) + "\n" + m.group(2),
                           path.read_text(), flags=re.S))
