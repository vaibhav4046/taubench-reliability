"""Pick the dev and held-out test task IDs from tau2's OWN retail split (split_tasks.json).

dev  = random sample of the official `train` split (tuned on)
test = random sample of the official `test` split (never inspected while tuning)
Fixed RNG seed so anyone can regenerate the same lists.
"""

import json
import random
import sys
from pathlib import Path

N_DEV, N_TEST, SEED = int(sys.argv[1]), int(sys.argv[2]), 2026

root = Path(__file__).resolve().parent.parent
split = json.loads((root / "tau2-bench/data/tau2/domains/retail/split_tasks.json").read_text())
rng = random.Random(SEED)
out = root / "splits"
out.mkdir(exist_ok=True)
for name, src, n in [("dev", "train", N_DEV), ("test", "test", N_TEST)]:
    ids = sorted(rng.sample(split[src], n), key=int)
    (out / f"{name}.txt").write_text(" ".join(ids) + "\n")
    print(name, f"({n} of {len(split[src])} '{src}' tasks):", " ".join(ids))
