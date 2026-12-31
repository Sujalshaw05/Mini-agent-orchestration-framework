"""Provider-neutral messages, plus a scripted model for tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .tools import Tool


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str | None = None


@dataclass
class ToolResult:
    name: str
    response: dict
    id: str | None = None


@dataclass
class Message:
    role: str  # "user", "model" or "tool"
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)
    raw: str | None = None  # provider's original reply as JSON


class LLM(Protocol):
    def generate(self, messages: Sequence[Message], tools: Sequence[Tool]) -> Message: ...


class FakeLLM:
    def __init__(self, *replies: Message):
        self.replies = list(replies)

    def generate(self, messages, tools) -> Message:
        return self.replies.pop(0)
