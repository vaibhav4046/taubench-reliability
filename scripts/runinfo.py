"""Wall-clock time, termination reasons, and agent turns per run (from tau2 results.json).

Usage: uv run --project tau2-bench python scripts/runinfo.py <results.json> [...]
"""

import sys
from collections import Counter
from datetime import datetime

from tau2.data_model.simulation import Results

for path in sys.argv[1:]:
    res = Results.load(path)
    sims = res.simulations
    starts = [datetime.fromisoformat(s.start_time) for s in sims]
    ends = [datetime.fromisoformat(s.end_time) for s in sims]
    wall = (max(ends) - min(starts)).total_seconds() / 60
    reasons = Counter(str(s.termination_reason).split(".")[-1] for s in sims)
    turns = [sum(1 for m in s.messages if getattr(m, "role", "") == "assistant") for s in sims]
    print(f"{path}: sims={len(sims)} wall_min={wall:.1f} "
          f"mean_sim_min={sum(s.duration for s in sims) / len(sims) / 60:.2f} "
          f"mean_agent_msgs={sum(turns) / len(turns):.1f} reasons={dict(reasons)}")
