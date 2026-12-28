# Agent Workflow Lab

A small, offline lab for how agent workflows are put together: prompt
templates, sequential chains, tools a model can call, conversation
memory, and an agent loop that plans steps, runs tools, observes the
results, and synthesizes a final answer.

The planner here is rule-based and deterministic, so everything runs
with no API key and no network. In a framework such as LangChain the
planner is a language model; the loop around it — model → tool →
model → decision, with memory — is the same, and each piece here maps
to its framework counterpart (prompt templates, chains, tool
registry, memory, agent executor).

## Features

- **Prompt templates** (`app/chains.py`) — `PromptTemplate` renders
  `{variables}` and raises if any required variable is missing
- **Sequential chains** (`app/chains.py`) — `SequentialChain` runs
  named steps in order, threading a shared context dict so each step
  can use earlier results
- **Tools** (`app/tools.py`) — a registry of `calculator` (safe
  arithmetic via `ast`, no `eval()`), `word_count`, and `lookup`
  (small built-in knowledge base), with a dispatcher that validates
  the tool name
- **Memory** (`app/memory.py`) — `ConversationMemory` keeps a bounded
  window of recent turns and renders them back as prompt text
- **Agent executor** (`app/agent.py`) — `AgentExecutor` plans tool
  steps for a goal, executes them up to `max_steps`, records a
  thought/action/observation trace, handles tool errors as
  observations instead of crashing, and stores the exchange in memory

## Tech stack

Python, pytest. No third-party runtime dependencies.

## Run

```bash
pip install -r requirements.txt
python -m app.cli
```

The CLI runs a short chain, then three goals through the agent,
printing the thought/action/observation trace and the memory.

Use it as a library:

```python
from app.agent import AgentExecutor
from app.chains import PromptTemplate, SequentialChain

agent = AgentExecutor()
result = agent.run("What is the capital of France, and what is 12 * 8 + 4?")
print(result["answer"])
# capital of france = Paris; 12 * 8 + 4 = 100.
for step in result["steps"]:
    print(step["action"], step["argument"], "->", step["observation"])
# lookup capital of france -> Paris
# calculator 12 * 8 + 4 -> 100

chain = SequentialChain([
    ("prompt", lambda ctx: PromptTemplate("Answer: {goal}").render(goal=ctx["goal"])),
    ("shout", lambda ctx: ctx["prompt"].upper()),
])
print(chain.run(goal="hello")["shout"])
# ANSWER: HELLO
```

## Tests

```bash
python -m pytest
```

## Project structure

```text
app/ (agent, chains, memory, tools, cli) · tests/test_agent_workflow.py
```

MIT License — see LICENSE.
