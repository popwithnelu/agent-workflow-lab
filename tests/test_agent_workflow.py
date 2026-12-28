import pytest

from app.agent import AgentExecutor
from app.chains import PromptTemplate, SequentialChain
from app.memory import ConversationMemory
from app.tools import calculator, dispatch, lookup, word_count


def test_prompt_template_requires_all_variables():
    template = PromptTemplate("Summarize {topic} for {audience}")
    assert template.variables == ["audience", "topic"]
    assert template.render(topic="agents", audience="beginners") == \
        "Summarize agents for beginners"
    with pytest.raises(ValueError):
        template.render(topic="agents")


def test_sequential_chain_threads_context():
    chain = SequentialChain([
        ("doubled", lambda ctx: ctx["n"] * 2),
        ("label", lambda ctx: f"result={ctx['doubled']}"),
    ])
    assert chain.run(n=21) == {"n": 21, "doubled": 42, "label": "result=42"}
    with pytest.raises(ValueError):
        SequentialChain([])


def test_memory_keeps_only_recent_window():
    memory = ConversationMemory(max_turns=2)
    memory.add("user", "one")
    memory.add("assistant", "two")
    memory.add("user", "three")
    assert len(memory) == 2
    assert memory.as_text() == "assistant: two\nuser: three"
    assert memory.recent(1) == [{"role": "user", "text": "three"}]


def test_calculator_is_safe_and_correct():
    assert calculator("2 + 3 * 4") == 14
    assert calculator("(2 + 3) ** 2") == 25
    with pytest.raises(ValueError):
        calculator("__import__('os')")


def test_tools_and_dispatch_validation():
    assert word_count("agents chain tools") == 3
    assert lookup("Capital of Japan?") == "Tokyo"
    assert dispatch("calculator", "6 * 7") == 42
    with pytest.raises(ValueError):
        dispatch("nope", "x")
    with pytest.raises(ValueError):
        lookup("capital of Atlantis")


def test_agent_plans_and_runs_multiple_steps():
    agent = AgentExecutor()
    result = agent.run("What is the capital of France, and what is 12 * 8 + 4?")
    assert [s["action"] for s in result["steps"]] == ["lookup", "calculator"]
    assert result["steps"][0]["observation"] == "Paris"
    assert result["steps"][1]["observation"] == 100
    assert "Paris" in result["answer"] and "100" in result["answer"]
    assert result["truncated"] is False
    assert len(agent.memory) == 2  # user goal + assistant answer


def test_agent_word_count_goal():
    result = AgentExecutor().run("Count the words in: one two three four")
    assert result["steps"][0]["action"] == "word_count"
    assert result["steps"][0]["observation"] == 4


def test_agent_respects_max_steps():
    agent = AgentExecutor(max_steps=1)
    result = agent.run("capital of France and capital of Japan and 2 + 2")
    assert len(result["steps"]) == 1
    assert result["truncated"] is True


def test_agent_without_fitting_tool_still_answers():
    result = AgentExecutor().run("Tell me a story about the sea")
    assert result["steps"] == []
    assert "No tool fits" in result["answer"]
    with pytest.raises(ValueError):
        AgentExecutor().run("   ")
