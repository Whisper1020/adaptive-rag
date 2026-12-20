"""Trusted request-only bindings. Never populated from model or graph input."""

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable

from ..tools.base import ToolContext


@dataclass(frozen=True)
class Binding:
    identity: ToolContext
    progress: Callable[[str], None]
    read_only: bool = False
    private: bool = False


binding: ContextVar[Binding | None] = ContextVar("binding", default=None)
