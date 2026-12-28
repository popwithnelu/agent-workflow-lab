"""Tools an agent can call, with a validating dispatcher.

Each tool is a plain Python function registered with a name and a
one-line description — the same shape agent frameworks expose to a
model so it can decide which tool a step needs.
"""

import ast
import operator

KNOWLEDGE = {
    "capital of france": "Paris",
    "capital of japan": "Tokyo",
    "capital of india": "New Delhi",
    "speed of light": "299,792 km/s",
}

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> float:
    """Evaluate a basic arithmetic expression safely (no eval())."""
    if not expression.strip():
        raise ValueError("expression must be non-empty")
    result = _eval(ast.parse(expression, mode="eval"))
    return int(result) if float(result).is_integer() else result


def word_count(text: str) -> int:
    return len(text.split())


def lookup(topic: str) -> str:
    key = topic.strip().lower().rstrip("?.")
    if key not in KNOWLEDGE:
        raise ValueError(f"no knowledge entry for {topic!r}")
    return KNOWLEDGE[key]


TOOLS = {
    "calculator": {"description": "Evaluate an arithmetic expression.", "fn": calculator},
    "word_count": {"description": "Count the words in a piece of text.", "fn": word_count},
    "lookup": {"description": "Look up a short factual topic.", "fn": lookup},
}


def dispatch(name: str, argument: str):
    """Run a registered tool by name, validating the tool exists."""
    if name not in TOOLS:
        raise ValueError(f"unknown tool {name!r}; available: {sorted(TOOLS)}")
    return TOOLS[name]["fn"](argument)
