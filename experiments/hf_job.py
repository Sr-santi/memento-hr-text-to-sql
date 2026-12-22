# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers>=5", "peft", "duckdb", "pandas", "matplotlib"]
# ///
"""Runs the harness-adapter experiment (adapter.py) on a Hugging Face Jobs GPU instead of the laptop (see E14).

Mounts: /code = this experiments/ folder (read-only), /out = a writable HF bucket for the results.
It runs `adapter.py base`, then `adapter.py train right STEPS SEED` for each seed, and copies runs/ and registry.jsonl to /out after each,
so partial results survive. Locally, `hf_pull.py` merges them back into the register.

    hf jobs uv run --flavor t4-small --timeout 75m -e GIT_COMMIT=$(git rev-parse --short HEAD) \
        -v ./experiments:/code -v hf://buckets/USER/memento-hr-runs:/out experiments/hf_job.py 150 1 2 3
"""
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

CODE, OUT, WORK = Path("/code"), Path("/out"), Path("/work")
CSV_URL = ("https://huggingface.co/spaces/Zhibekaa/female_male_salary_dep/resolve/main/"
           "WA_Fn-UseC_-HR-Employee-Attrition.csv?download=true")
steps, seeds = (sys.argv[1], sys.argv[2:] or ["1"]) if len(sys.argv) > 1 else ("150", ["1"])

shutil.copytree(CODE, WORK / "experiments", ignore=shutil.ignore_patterns("runs", "__pycache__"))
(WORK / "experiments" / "runs").mkdir()
(WORK / "data").mkdir()
urllib.request.urlretrieve(CSV_URL, WORK / "data" / "hr_attrition.csv")
subprocess.run(["nvidia-smi"], check=False)

if steps == "async":  # hf_job.py async <async_rl.py arguments>: E20, E21
    env = os.environ | {"ASYNC_OUT": str(OUT / "async")}
    sys.exit(subprocess.run([sys.executable, "experiments/async_rl.py", *seeds], cwd=WORK, env=env).returncode)

failed = []
for args in [["base"]] * (not os.environ.get("SKIP_BASE")) + [["train", "right", steps, seed] for seed in seeds]:
    if subprocess.run([sys.executable, "experiments/adapter.py", *args], cwd=WORK).returncode:
        failed.append(args)  # keep going: the other seeds and whatever this one saved still get copied
    shutil.copytree(WORK / "experiments" / "runs", OUT / "runs", dirs_exist_ok=True)
    shutil.copy(WORK / "experiments" / "registry.jsonl", OUT / "registry.jsonl")
    print("saved to /out after", args, flush=True)
sys.exit(f"failed: {failed}" if failed else 0)
