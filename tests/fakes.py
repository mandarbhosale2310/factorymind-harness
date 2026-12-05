"""Hermetic test doubles shared by unit and workflow tests."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from factorymind.graph.router import ChatMessage, LLMResult

Responder = Callable[[str, Sequence[ChatMessage]], str]


@dataclass
class LLMCall:
    model: str
    messages: tuple[ChatMessage, ...]
    max_tokens: int


@dataclass
class ScriptedLLM:
    """Answers from a responder function; records every call. Never touches the network."""

    responder: Responder
    tokens_per_call: tuple[int, int] = (50, 20)
    calls: list[LLMCall] = field(default_factory=list)

    async def complete(
        self, *, model: str, messages: Sequence[ChatMessage], max_tokens: int
    ) -> LLMResult:
        self.calls.append(LLMCall(model, tuple(messages), max_tokens))
        prompt, completion = self.tokens_per_call
        return LLMResult(
            text=self.responder(model, messages),
            model=model,
            prompt_tokens=prompt,
            completion_tokens=completion,
        )

    def models_used(self) -> list[str]:
        return [c.model for c in self.calls]


def schema_title(messages: Sequence[ChatMessage]) -> str:
    """The Pydantic model title the router asked for (from the system prompt's schema)."""
    system = messages[0].content
    schema = json.loads(system.split("matching this JSON schema:\n", 1)[1])
    return str(schema["title"])
