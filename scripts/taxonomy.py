"""Coarse, automatic failure taxonomy for tau2 runs (rule-based, no LLM).

Usage: uv run --project tau2-bench python scripts/taxonomy.py <results.json> [...]
Each failed simulation (reward < 1) gets exactly one label, checked in this order:
  infra_error     - episode crashed (e.g. malformed tool-call JSON)
  transfer        - agent called transfer_to_human_agents
  no_write        - agent made no state-changing call at all
  wrong_args      - a write call has the right tool name but different arguments
  extra_or_wrong  - a write call whose tool name is not in the expected actions
  incomplete      - every write made was correct, but some expected writes are missing
  other           - writes match exactly; failed on another check (e.g. NL assertion)
"""

import json
import sys
from collections import Counter

READ_PREFIXES = ("get_", "find_", "list_", "calculate", "think")
TRANSFER = "transfer_to_human_agents"


def key(name: str, args: dict) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True)}"


def label(sim, task) -> str:
    if str(sim.termination_reason).lower().endswith("infrastructure_error"):
        return "infra_error"
    made = [
        (tc.name, tc.arguments)
        for m in sim.messages
        if getattr(m, "role", "") == "assistant"
        for tc in (getattr(m, "tool_calls", None) or [])
        if not tc.name.startswith(READ_PREFIXES)
    ]
    if any(n == TRANSFER for n, _ in made):
        return "transfer"
    if not made:
        return "no_write"
    expected = [
        (a.name, a.arguments)
        for a in (task.evaluation_criteria.actions or [])
        if not a.name.startswith(READ_PREFIXES)
    ]
    exp_keys = {key(n, a) for n, a in expected}
    exp_names = {n for n, _ in expected}
    wrong = [(n, a) for n, a in made if key(n, a) not in exp_keys]
    if any(n in exp_names for n, _ in wrong):
        return "wrong_args"
    if wrong:
        return "extra_or_wrong"
    if {key(n, a) for n, a in made} != exp_keys:
        return "incomplete"
    return "other"


if __name__ == "__main__":
    from tau2.data_model.simulation import Results

    for path in sys.argv[1:]:
        res = Results.load(path)
        tasks = {str(t.id): t for t in res.tasks}
        failed = [s for s in res.simulations if not (s.reward_info and s.reward_info.reward >= 1.0)]
        counts = Counter(label(s, tasks[str(s.task_id)]) for s in failed)
        print(json.dumps({"file": path, "failed": len(failed), "labels": dict(counts.most_common())}))
