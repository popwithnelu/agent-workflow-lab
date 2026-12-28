"""Prompt templates and sequential chains.

A chain pipes the output of one step into the next — the basic
building block behind agent workflows: render a prompt, call a model,
transform the result, feed it onward.
"""

import re


class PromptTemplate:
    """A template with {variables} that must all be supplied."""

    def __init__(self, template: str):
        self.template = template
        self.variables = sorted(set(re.findall(r"\{(\w+)\}", template)))

    def render(self, **values) -> str:
        missing = [v for v in self.variables if v not in values]
        if missing:
            raise ValueError(f"missing template variables: {missing}")
        return self.template.format(**{v: values[v] for v in self.variables})


class SequentialChain:
    """Run named steps in order, threading a shared context dict.

    Each step is a callable taking the context dict and returning a
    value, stored under the step's name for later steps to use.
    """

    def __init__(self, steps: list[tuple[str, object]]):
        if not steps:
            raise ValueError("a chain needs at least one step")
        names = [name for name, _ in steps]
        if len(set(names)) != len(names):
            raise ValueError("step names must be unique")
        self.steps = steps

    def run(self, **initial) -> dict:
        context = dict(initial)
        for name, step in self.steps:
            context[name] = step(context)
        return context
