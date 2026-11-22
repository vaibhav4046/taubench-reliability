"""Print one compact block per failed simulation, for building the failure taxonomy.

Usage: uv run --project tau2-bench python scripts/failures.py <results.json>
Shows termination reason, the write calls the agent made vs. the task's expected
write actions, and the DB / NL-assertion verdicts. Run on DEV results only.
"""

import json
import sys

from tau2.data_model.simulation import Results

res = Results.load(sys.argv[1])
tasks = {str(t.id): t for t in res.tasks}
for sim in res.simulations:
    ri = sim.reward_info
    if ri and ri.reward >= 1.0:
        continue
    task = tasks[str(sim.task_id)]
    expected = [
        f"{a.name}({json.dumps(a.arguments)})"
        for a in (task.evaluation_criteria.actions or [])
        if not a.name.startswith(("get_", "find_", "list_", "calculate"))
    ]
    made = [
        f"{tc.name}({json.dumps(tc.arguments)})"
        for m in sim.messages
        for tc in (getattr(m, "tool_calls", None) or [])
        if getattr(m, "role", "") == "assistant"
        and not tc.name.startswith(("get_", "find_", "list_", "calculate"))
    ]
    n_turns = sum(1 for m in sim.messages if getattr(m, "role", "") == "assistant")
    nl = [(a.nl_assertion, a.met) for a in (ri.nl_assertions or [])] if ri else []
    print(f"=== task {sim.task_id} trial {sim.trial} | {sim.termination_reason} | "
          f"db_match={ri.db_check.db_match if ri and ri.db_check else None} | agent_turns={n_turns}")
    print("  expected:", expected)
    print("  made:    ", made)
    for text, met in nl:
        if not met:
            print("  NL unmet:", text[:150])
