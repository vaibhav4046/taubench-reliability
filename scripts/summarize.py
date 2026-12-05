"""Summarize a tau2 run: pass^k, per-task success counts, token cost.

Usage: uv run --project tau2-bench python scripts/summarize.py <results.json> [...]
Uses tau2's own loader, and the same pass^k formula as tau2's `pass_hat_k`
(tau2/metrics/agent_metrics.py @ 768f3d8), so numbers match `tau2 view`.
The math is kept tau2-free so it can be unit-tested (tests/).
"""

import json
import math
import sys
from collections import defaultdict


def pass_hat_k(num_trials: int, success_count: int, k: int) -> float:
    """pass^k for one task (Yao et al. 2024); identical to tau2's pass_hat_k."""
    if num_trials < k:
        raise ValueError(f"Number of trials {num_trials} is less than k {k}.")
    return math.comb(success_count, k) / math.comb(num_trials, k)


def mean_pass_hat_k(rewards_by_task: dict[str, list[float]], k: int) -> float:
    """Average pass^k over tasks; a trial succeeds when its reward is >= 1."""
    return sum(
        pass_hat_k(len(v), sum(1 for r in v if r >= 1.0), k)
        for v in rewards_by_task.values()
    ) / len(rewards_by_task)


def summarize(path: str) -> dict:
    from tau2.data_model.simulation import Results

    results = Results.load(path)
    by_task: dict[str, list[float]] = defaultdict(list)
    db_only: dict[str, list[float]] = defaultdict(list)  # judge-free: final DB state only
    infra = 0
    agent_cost = user_cost = 0.0
    for sim in results.simulations:
        # Infra errors count as failures (reward 0), as in tau2; reported separately.
        if str(sim.termination_reason).lower().endswith("infrastructure_error"):
            infra += 1
        reward = sim.reward_info.reward if sim.reward_info else 0.0
        by_task[str(sim.task_id)].append(reward)
        dbc = sim.reward_info.db_check if sim.reward_info else None
        db_only[str(sim.task_id)].append(1.0 if dbc and dbc.db_match else 0.0)
        agent_cost += sim.agent_cost or 0.0
        user_cost += sim.user_cost or 0.0
    k_max = min(len(v) for v in by_task.values())
    out = {
        "file": path,
        "tasks": len(by_task),
        "trials_per_task": k_max,
        "simulations": sum(len(v) for v in by_task.values()),
        "infra_errors": infra,
        "avg_reward": sum(sum(v) for v in by_task.values())
        / sum(len(v) for v in by_task.values()),
        "agent_cost_usd": round(agent_cost, 4),
        "user_cost_usd": round(user_cost, 4),
        "successes_per_task": {
            t: int(sum(1 for r in v if r >= 1.0)) for t, v in sorted(by_task.items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0])
        },
    }
    for k in range(1, k_max + 1):
        out[f"pass^{k}"] = mean_pass_hat_k(by_task, k)
        out[f"db_only_pass^{k}"] = mean_pass_hat_k(db_only, k)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(summarize(p), indent=2))
