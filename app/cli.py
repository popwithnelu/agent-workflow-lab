"""CLI demo: run a few goals through the agent and print the trace."""

from .agent import AgentExecutor
from .chains import PromptTemplate, SequentialChain

GOALS = [
    "What is the capital of France, and what is 12 * 8 + 4?",
    "Count the words in: agents chain tools memory and decisions together",
    "What is the speed of light?",
]


def main() -> None:
    chain = SequentialChain([
        ("prompt", lambda ctx: PromptTemplate(
            "Answer using tools when needed: {goal}").render(goal=ctx["goal"])),
        ("shout", lambda ctx: ctx["prompt"].upper()),
    ])
    print(chain.run(goal=GOALS[0])["prompt"], "\n")

    agent = AgentExecutor()
    for goal in GOALS:
        result = agent.run(goal)
        print(f"Goal: {goal}")
        for step in result["steps"]:
            print(f"  thought: {step['thought']}")
            print(f"  action:  {step['action']}({step['argument']!r})"
                  f" -> {step['observation']}")
        print(f"Answer: {result['answer']}\n")
    print("Memory:\n" + agent.memory.as_text())


if __name__ == "__main__":
    main()
