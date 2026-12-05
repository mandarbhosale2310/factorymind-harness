"""Checkpointer backends: in-memory (hermetic) or Postgres (``-m integration``)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

import pytest
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from factorymind.config import HarnessSettings
from factorymind.graph.state import checkpoint_serializer
from factorymind.graph.workflow import postgres_checkpointer

BACKENDS = ["hermetic", pytest.param("integration", marks=pytest.mark.integration)]

CheckpointerFactory = Callable[[], AbstractAsyncContextManager[BaseCheckpointSaver[Any]]]


def checkpointer_factory(backend: str) -> CheckpointerFactory:
    """Each call yields a checkpointer on the same store (Postgres: a fresh connection)."""
    if backend == "hermetic":
        shared = InMemorySaver(serde=checkpoint_serializer())

        @asynccontextmanager
        async def memory() -> AsyncIterator[BaseCheckpointSaver[Any]]:
            yield shared

        return memory

    url = HarnessSettings().database_url
    return lambda: postgres_checkpointer(url)
