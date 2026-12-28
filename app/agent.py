"""A small agent executor: plan -> tool -> observe -> decide.

The planner here is rule-based and deterministic, so the whole loop
runs offline with no API key. In a framework such as LangChain the
planner is a language model; the loop around it — choose a tool, run
it, observe the result, decide whether another step is needed, then
synthesize a final answer — is exactly the same.
"""

import re

from .memory import ConversationMemory
from .tools import dispatch

_MATH = re.compile(r"(\d+(?:\.\d+)?\s*(?:[-+*/^]\s*\d+(?:\.\d+)?\s*)+)")
# Normalize ^ to ** for the calculator.
_COUNT = re.compile(r"count (?:the )?words in[:\s]+(.+)", re.IGNORECASE)
_LOOKUP = re.compile(r"(capital of \w+|speed of light)", re.IGNORECASE)


class AgentExecutor:
    """Plans tool steps for a goal, executes them, and answers."""

    def __init__(self, max_steps: int = 5, memory: ConversationMemory | None = None):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.max_steps = max_steps
        self.memory = memory or ConversationMemory()

    def plan(self, goal: str) -> list[dict]:
        """Turn a goal into an ordered list of tool steps."""
        steps = []
        for match in _LOOKUP.finditer(goal):
            steps.append({"tool": "lookup", "argument": match.group(1).lower()})
        for match in _MATH.finditer(goal):
            expr = match.group(1).strip().replace("^", "**")
            steps.append({"tool": "calculator", "argument": expr})
        count = _COUNT.search(goal)
        if count:
            steps.append({"tool": "word_count", "argument": count.group(1).strip(" .")})
        return steps

    def run(self, goal: str) -> dict:
        """Execute the plan, recording a thought/action/observation trace."""
        if not goal.strip():
            raise ValueError("goal must be non-empty")
        self.memory.add("user", goal)
        planned = self.plan(goal)
        trace, findings = [], []
        truncated = len(planned) > self.max_steps
        for step in planned[: self.max_steps]:
            thought = f"I need the {step['tool']} tool for: {step['argument']}"
            try:
                observation = dispatch(step["tool"], step["argument"])
                findings.append(f"{step['argument']} = {observation}")
            except ValueError as exc:
                observation = f"error: {exc}"
            trace.append(
                {"thought": thought, "action": step["tool"],
                 "argument": step["argument"], "observation": observation}
            )
        if findings:
            answer = "; ".join(findings) + "."
        elif trace:
            answer = "I tried the available tools but could not complete that."
        else:
            answer = f"No tool fits that goal yet; noted: {goal.strip()}"
        self.memory.add("assistant", answer)
        return {"goal": goal, "answer": answer, "steps": trace,
                "truncated": truncated}
