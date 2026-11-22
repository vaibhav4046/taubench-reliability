"""`tau2` CLI with the guarded agent registered. Same flags as `tau2 run`; add `--agent guarded_agent`.

tau2 hard-codes the NL-assertion judge (gpt-5.4-mini) with no CLI flag. If TAU2_JUDGE_MODEL is
set, this wrapper points that judge at it instead (TAU2_JUDGE_ARGS = JSON of extra litellm args),
so a run can be fully local. Both arms of the experiment use the same judge.
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tau2.evaluator.evaluator_nl_assertions as nl  # noqa: E402
from guarded_agent import create_guarded_agent  # noqa: E402
from tau2.cli import main  # noqa: E402
from tau2.registry import registry  # noqa: E402

registry.register_agent_factory(create_guarded_agent, "guarded_agent")

if os.environ.get("TAU2_JUDGE_MODEL"):
    nl.DEFAULT_LLM_NL_ASSERTIONS = os.environ["TAU2_JUDGE_MODEL"]
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = json.loads(os.environ.get("TAU2_JUDGE_ARGS", "{}"))

if __name__ == "__main__":
    main()
