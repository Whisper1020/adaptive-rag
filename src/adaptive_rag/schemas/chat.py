from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

SessionId = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=2000)
    session_id: SessionId | None = None


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: SessionId
    confirm: StrictBool


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    trace_id: str
    strategy: str
    intent: str | None = None
    complexity: dict | None = None
    citations: list[dict] = Field(default_factory=list)
    pending_action: dict | None = None
    refused: bool = False
    error_code: str | None = None
    token_usage: dict = Field(default_factory=dict)
    latency: dict = Field(default_factory=dict)
    tools: list[dict] = Field(default_factory=list)
    source: str
