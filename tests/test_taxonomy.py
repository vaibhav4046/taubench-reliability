"""Failure taxonomy: unit cases plus a regression check against results/taxonomy.jsonl."""

import json
from collections import Counter
from pathlib import Path

import pytest

from taxonomy import label

RESULTS = Path(__file__).resolve().parents[1] / "results"


class NS(dict):
    """dict with attribute access, standing in for tau2's pydantic objects."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def sim(*calls, termination="user_stop"):
    msgs = [NS(role="assistant", tool_calls=[NS(name=n, arguments=a) for n, a in calls])]
    return NS(termination_reason=termination, messages=msgs)


TASK = NS(evaluation_criteria=NS(actions=[
    NS(name="get_order_details", arguments={"order_id": "#1"}),
    NS(name="cancel_pending_order", arguments={"order_id": "#1", "reason": "no longer needed"}),
    NS(name="modify_user_address", arguments={"user_id": "u1"}),
]))
CANCEL = ("cancel_pending_order", {"order_id": "#1", "reason": "no longer needed"})
ADDRESS = ("modify_user_address", {"user_id": "u1"})


@pytest.mark.parametrize("s,expected", [
    (sim(termination="infrastructure_error"), "infra_error"),
    (sim(CANCEL, ("transfer_to_human_agents", {})), "transfer"),
    (sim(("get_order_details", {"order_id": "#1"})), "no_write"),
    (sim(("cancel_pending_order", {"order_id": "#1", "reason": "ordered by mistake"})), "wrong_args"),
    (sim(CANCEL, ADDRESS, ("return_delivered_order_items", {})), "extra_or_wrong"),
    (sim(CANCEL), "incomplete"),
    (sim(CANCEL, ADDRESS), "other"),
])
def test_label(s, expected):
    assert label(s, TASK) == expected


EXPECTED = [json.loads(line) for line in (RESULTS / "taxonomy.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("entry", EXPECTED, ids=lambda e: Path(e["file"]).parent.name)
def test_committed_taxonomy_reproduces(entry):
    data = json.loads((RESULTS / Path(entry["file"]).parent.name / "results.json").read_text(encoding="utf-8"), object_hook=NS)
    tasks = {str(t.id): t for t in data.tasks}
    failed = [s for s in data.simulations if not (s.reward_info and s.reward_info.reward >= 1.0)]
    assert len(failed) == entry["failed"]
    assert dict(Counter(label(s, tasks[str(s.task_id)]) for s in failed)) == entry["labels"]
