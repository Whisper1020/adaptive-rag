from dataclasses import dataclass
from typing import Literal

TextMode = Literal["body", "section", "full"]
ContextMode = Literal["chunk", "parent"]


@dataclass(frozen=True, slots=True)
class Settings:
    top_k: int = 5
    text_mode: TextMode = "section"
    context: ContextMode = "chunk"
    max_context_chars: int = 4000

    def __post_init__(self):
        if self.top_k < 1 or self.max_context_chars < 1:
            raise ValueError("top_k 和上下文预算必须为正数")
        if self.context not in {"chunk", "parent"} or self.text_mode not in {
            "section",
            "body",
            "full",
        }:
            raise ValueError("无效的上下文或检索模式")
