from typing import TypedDict

from ..guardrails.faithfulness import FaithfulnessResult
from ..retrieval.base import Hit
from ..retrieval.context import Context
from ..schemas.answer import Answer
from .intent import IntentResult
from .router import ComplexityResult, RetrievalStrategy


class AgentInput(TypedDict):
    user_query: str


class AgentState(AgentInput, total=False):
    business: dict
    trace_id: str
    intent: IntentResult
    classification: dict
    complexity: ComplexityResult
    routing: dict
    strategy: RetrievalStrategy
    hits: list[Hit]
    context: Context
    rounds: list[dict]
    partial_grade: dict
    retrieval_status: str
    stop_reason: str
    draft: Answer | None
    answer: Answer | None
    check: FaithfulnessResult | None
    checks: list[dict]
    validations: list[str]
    attempts: int
    self_corrected: bool
    refusal_reason: str | None
    nodes: list[str]
    calls: list[dict]
    latency: dict[str, float]
    failures: list[str]
