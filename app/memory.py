"""Conversation memory for an agent workflow.

Memory is what turns isolated model calls into a conversation: each
turn is stored, and a bounded window of recent turns can be rendered
back into the next prompt.
"""


class ConversationMemory:
    """A bounded store of (role, text) turns."""

    def __init__(self, max_turns: int = 10):
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.max_turns = max_turns
        self._turns: list[dict] = []

    def add(self, role: str, text: str) -> None:
        if not role or not text:
            raise ValueError("role and text must be non-empty")
        self._turns.append({"role": role, "text": text})
        # Keep only the most recent window.
        self._turns = self._turns[-self.max_turns :]

    def recent(self, n: int | None = None) -> list[dict]:
        if n is None:
            return list(self._turns)
        if n < 1:
            raise ValueError("n must be at least 1")
        return list(self._turns[-n:])

    def as_text(self) -> str:
        return "\n".join(f"{t['role']}: {t['text']}" for t in self._turns)

    def clear(self) -> None:
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)
