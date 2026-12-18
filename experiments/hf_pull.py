"""Merges results from an HF Jobs run (hf_job.py) into the local register.
    hf buckets sync hf://buckets/USER/memento-hr-runs /tmp/memento-hr-runs
    uv run python experiments/hf_pull.py /tmp/memento-hr-runs"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from track import REGISTRY, RUNS, render

src = Path(sys.argv[1])
local = {l["id"]: l for l in map(json.loads, REGISTRY.read_text().splitlines())}
remote = [json.loads(l) for l in (src / "registry.jsonl").read_text().splitlines()]
new = [l for l in remote if l["id"] not in local]
for l in new:
    shutil.copytree(src / "runs" / l["id"], RUNS / l["id"], dirs_exist_ok=True)
    local[l["id"]] = l
if (src / "runs" / "_adapters").exists():  # LoRA weights stay out of git (.gitignore)
    shutil.copytree(src / "runs" / "_adapters", RUNS / "_adapters", dirs_exist_ok=True)
REGISTRY.write_text("".join(json.dumps(l, ensure_ascii=False, default=str) + "\n" for l in local.values()))
render(list(local.values()))
print("merged:", [l["id"] for l in new] or "nothing new")
