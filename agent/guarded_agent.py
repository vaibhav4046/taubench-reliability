"""Guarded agent: stock tau2 LLMAgent + a pre-execution check on state-changing tool calls.

Domain-agnostic. The only domain knowledge it uses is what every tau2 agent gets:
the policy text and each tool's READ/WRITE type (set by the domain's @is_tool decorator).

Flow per agent turn:
  1. The base LLM proposes a message (text or tool call), exactly as LLMAgent does.
  2. If the proposal contains a WRITE tool call, a verifier LLM call reviews it against
     the policy and the conversation so far and returns {"approve": bool, "issues": str}.
  3. Approved -> the call goes out unchanged.
     Rejected -> the call is NOT executed. The agent sees a synthetic tool result
     ("BLOCKED by pre-execution check: <issues>") and generates again. At most
     MAX_REVISIONS rejections per turn; after that the latest proposal goes out as is.
"""

from __future__ import annotations

import json
import re
from typing import Optional

from loguru import logger
from pydantic import BaseModel

from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.environment.toolkit import TOOL_TYPE_ATTR, ToolType
from tau2.utils.llm_utils import generate

import os

MAX_REVISIONS = 2
# Which fixes are on (comma list): "prompt" = working-rules addendum, "verify" = write guard.
FIXES = set(filter(None, os.environ.get("GUARD_FIXES", "prompt,verify").split(",")))

# Domain-agnostic working rules appended to the system prompt. Written from the dev
# failure taxonomy (wrong variant picked, requests left undone), not from any task.
WORKING_RULES = """

<working_rules>
- At the start, list to yourself every separate thing the user wants. Handle each one.
  Before you end the conversation or say goodbye, check that every item on that list is
  done or that the user explicitly dropped it.
- When the user asks for something by its attributes (for example a colour, size, or
  "the cheapest one that ..."), compare EVERY attribute of every candidate in the tool
  result before choosing. Say which candidate you picked and why.
- If the user cannot provide a detail, first look for it in information you already
  retrieved (their profile, other orders) and offer it to them to confirm.
- Do exactly the action the user asked for. Do not substitute a bigger or different
  action (for example cancelling a whole order when one item should change).
</working_rules>"""

VERIFIER_PROMPT = """You review ONE proposed state-changing tool call by a customer-service agent BEFORE it runs.
The tool call cannot be undone. Approve it only if ALL of these hold:

1. Policy: the action is allowed by the <policy> for this customer and this situation
   (eligibility rules, limits, required facts checked with read tools first).
2. Confirmation: if the policy requires explicit confirmation, the agent listed the
   action details to the user and the user's most recent relevant reply clearly said yes
   to exactly this action.
3. Grounded arguments: every argument value comes from the user's own words or from an
   earlier tool result in the transcript (IDs, amounts, payment methods, passengers,
   flights, cabin). Nothing invented, guessed, or carried over from a different item.
   When an argument selects one option among several (a product variant, a record),
   check in the transcript that the chosen one matches EVERY attribute the user asked for.
4. Intent: the call matches what the user actually asked for, nothing extra.

Judge only from the policy and transcript. Do not approve because it "seems reasonable".

<policy>
{policy}
</policy>

<transcript>
{transcript}
</transcript>

<proposed_call>
{call}
</proposed_call>

Reply with ONLY a JSON object: {{"approve": true or false, "issues": "<empty if approved; otherwise the specific rule or fact that is violated and what the agent should do instead>"}}"""


class Verdict(BaseModel):
    approve: bool
    issues: str = ""


def _render(messages: list) -> str:
    lines = []
    for m in messages:
        role = getattr(m, "role", "?")
        role = getattr(role, "value", role)
        if getattr(m, "content", None):
            lines.append(f"[{role}] {m.content}")
        for tc in getattr(m, "tool_calls", None) or []:
            lines.append(f"[{role} -> tool] {tc.name}({json.dumps(tc.arguments)})")
    return "\n".join(lines)


def _parse_verdict(text: str) -> Verdict:
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise ValueError(f"verifier returned no JSON: {text!r:.200}")
    return Verdict.model_validate_json(match.group(0))


class GuardedAgent(LLMAgent):
    def __init__(self, *args, verifier_llm: Optional[str] = None, **kwargs):
        self.raw_policy = kwargs["domain_policy"]
        if "prompt" in FIXES:
            kwargs["domain_policy"] = self.raw_policy + WORKING_RULES
        super().__init__(*args, **kwargs)
        self.verifier_llm = verifier_llm or self.llm
        self.write_tools = {
            t.name
            for t in self.tools
            if getattr(getattr(t, "_func", None), TOOL_TYPE_ATTR, None) == ToolType.WRITE
        }

    def _verify(self, state: LLMAgentState, proposal: AssistantMessage) -> tuple[Verdict, float]:
        calls = [tc for tc in proposal.tool_calls or [] if tc.name in self.write_tools]
        prompt = VERIFIER_PROMPT.format(
            policy=self.raw_policy,
            transcript=_render(state.messages),
            call="\n".join(f"{c.name}({json.dumps(c.arguments)})" for c in calls),
        )
        reply = generate(
            model=self.verifier_llm,
            messages=[SystemMessage(role="system", content="You are a strict policy reviewer."),
                      UserMessage(role="user", content=prompt)],
            call_name="write_guard",
            **self.llm_args,
        )
        cost = getattr(reply, "cost", None) or 0.0
        try:
            return _parse_verdict(reply.content), cost
        except Exception as e:  # malformed verifier output must not block the agent
            logger.warning(f"write_guard: unparseable verdict, approving: {e}")
            return Verdict(approve=True), cost

    def _safe_generate(self, message: ValidAgentInputMessage, state: LLMAgentState) -> AssistantMessage:
        """Base generation; with the "retry" fix, a tool call whose arguments are not valid
        JSON is resampled (temperature 0.7) up to 2 times instead of crashing the episode."""
        if "retry" not in FIXES:
            return super()._generate_next_message(message, state)
        n, base_args = len(state.messages), self.llm_args
        try:
            for attempt in range(3):
                try:
                    return super()._generate_next_message(message, state)
                except json.JSONDecodeError as e:
                    del state.messages[n:]  # base method appended the input message
                    if attempt == 2:
                        raise
                    logger.warning(f"malformed tool-call JSON, resampling: {e}")
                    self.llm_args = {**base_args, "temperature": 0.7}
        finally:
            self.llm_args = base_args

    def _generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentState
    ) -> AssistantMessage:
        proposal = self._safe_generate(message, state)
        extra_cost = 0.0
        for _ in range(MAX_REVISIONS if "verify" in FIXES else 0):
            if not any(tc.name in self.write_tools for tc in proposal.tool_calls or []):
                break
            verdict, cost = self._verify(state, proposal)
            extra_cost += cost
            if verdict.approve:
                break
            logger.info(f"write_guard blocked {[tc.name for tc in proposal.tool_calls]}: {verdict.issues}")
            # Keep the blocked attempt in the agent's private history, answered by a
            # synthetic tool result, so the model sees why and can revise.
            state.messages.append(proposal)
            blocked = [
                ToolMessage(
                    id=tc.id,
                    role="tool",
                    requestor="assistant",
                    error=True,
                    content=f"BLOCKED by pre-execution check (not executed): {verdict.issues}",
                )
                for tc in proposal.tool_calls
            ]
            proposal = self._safe_generate(
                MultiToolMessage(role="tool", tool_messages=blocked) if len(blocked) > 1 else blocked[0],
                state,
            )
        if extra_cost and getattr(proposal, "cost", None) is not None:
            proposal.cost += extra_cost
        return proposal


def create_guarded_agent(tools, domain_policy, **kwargs):
    return GuardedAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        additional_stop_tool_names=kwargs.get("additional_stop_tool_names", frozenset()),
    )
