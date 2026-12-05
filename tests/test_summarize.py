"""pass^k math, plus a check that the committed raw results reproduce the README table."""

import json
from collections import defaultdict
from pathlib import Path

import pytest

from summarize import mean_pass_hat_k, pass_hat_k

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_pass_hat_k_basic():
    assert pass_hat_k(2, 2, 2) == 1.0
    assert pass_hat_k(2, 1, 2) == 0.0
    assert pass_hat_k(2, 1, 1) == 0.5
    assert pass_hat_k(4, 3, 2) == pytest.approx(3 / 6)  # C(3,2)/C(4,2)


def test_pass_hat_k_rejects_k_above_trials():
    with pytest.raises(ValueError):
        pass_hat_k(1, 1, 2)


def test_mean_pass_hat_k_averages_tasks():
    rewards = {"a": [1.0, 1.0], "b": [1.0, 0.0], "c": [0.0, 0.0]}
    assert mean_pass_hat_k(rewards, 1) == pytest.approx(0.5)
    assert mean_pass_hat_k(rewards, 2) == pytest.approx(1 / 3)


def test_partial_reward_is_not_success():
    assert mean_pass_hat_k({"a": [0.99, 1.0]}, 1) == 0.5


def load_rewards(run: str):
    """Rewards per task from a raw tau2 results.json (same rules as summarize())."""
    data = json.loads((RESULTS / run / "results.json").read_text(encoding="utf-8"))
    full, db_only = defaultdict(list), defaultdict(list)
    for sim in data["simulations"]:
        info = sim.get("reward_info")
        full[str(sim["task_id"])].append(info["reward"] if info else 0.0)
        dbc = info.get("db_check") if info else None
        db_only[str(sim["task_id"])].append(1.0 if dbc and dbc.get("db_match") else 0.0)
    return full, db_only


# (run, tasks, pass^1, pass^2, db-only pass^1, db-only pass^2) as printed in README.md
README_TABLE = [
    ("dev_baseline", 15, 0.433, 0.200, 0.433, 0.200),
    ("dev_guard_v1", 15, 0.233, 0.067, 0.233, 0.067),
    ("dev_guard_v2", 15, 0.600, 0.400, 0.600, 0.400),
    ("test_baseline", 20, 0.375, 0.200, 0.425, 0.250),
    ("test_final", 20, 0.450, 0.350, 0.475, 0.400),
]


@pytest.mark.parametrize("run,tasks,p1,p2,db1,db2", README_TABLE)
def test_committed_results_match_readme(run, tasks, p1, p2, db1, db2):
    full, db_only = load_rewards(run)
    assert len(full) == tasks
    assert all(len(v) == 2 for v in full.values())  # k = 2
    assert round(mean_pass_hat_k(full, 1), 3) == p1
    assert round(mean_pass_hat_k(full, 2), 3) == p2
    assert round(mean_pass_hat_k(db_only, 1), 3) == db1
    assert round(mean_pass_hat_k(db_only, 2), 3) == db2


@pytest.mark.parametrize("entry", json.loads((RESULTS / "summary.json").read_text(encoding="utf-8")))
def test_summary_json_matches_raw_results(entry):
    full, _ = load_rewards(Path(entry["file"]).parent.name)
    assert mean_pass_hat_k(full, 1) == pytest.approx(entry["pass^1"])
    assert mean_pass_hat_k(full, 2) == pytest.approx(entry["pass^2"])
