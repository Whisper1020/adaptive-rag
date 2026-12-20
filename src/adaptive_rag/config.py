from dataclasses import dataclass
from pathlib import Path
from typing import Literal

TextMode = Literal["body", "section", "full"]
ContextMode = Literal["chunk", "parent"]


@dataclass(frozen=True, slots=True)
class Settings:
    top_k: int = 5
    text_mode: TextMode = "section"
    context: ContextMode = "chunk"
    max_context_chars: int = 4000
    retriever: Literal["dense", "bm25", "hybrid"] = "dense"
    recall_k: int = 8
    rrf_k: int = 60
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rewrite: bool = False
    max_queries: int = 2
    rerank: bool = False
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_device: str = "cpu"
    reranker_batch_size: int = 8
    reranker_max_length: int = 512
    offline: bool = False

    multi_context: ContextMode = "parent"
    max_retrieval_hops: int = 3
    max_correction_attempts: int = 1

    business_db_path: Path = Path.home() / ".adaptive-rag" / "demo.sqlite3"
    demo_user: str = "u_demo"
    session_id: str = "cli"
    max_plan_steps: int = 6
    max_tool_calls: int = 6
    pending_action_ttl: int = 900
    skills_enabled: bool = True
    mcp_enabled: bool = False

    @classmethod
    def adaptive(cls, **overrides):
        return cls(**({"retriever": "hybrid", "rerank": True} | overrides))

    def __post_init__(self):
        if min(
            self.max_plan_steps, self.max_tool_calls, self.pending_action_ttl
        ) < 1 or not all(x.strip() for x in (self.demo_user, self.session_id)):
            raise ValueError("身份、步骤预算或确认期限无效")
        if self.multi_context not in {"chunk", "parent"} or self.max_retrieval_hops < 1:
            raise ValueError("无效的多轮证据设置")
        if self.max_correction_attempts not in (0, 1):
            raise ValueError("纠错只允许零次或一次")
        if self.top_k < 1 or self.max_context_chars < 1:
            raise ValueError("top_k 和上下文预算必须为正数")
        if self.context not in {"chunk", "parent"} or self.text_mode not in {
            "section",
            "body",
            "full",
        }:
            raise ValueError("无效的上下文或检索模式")
        if self.retriever not in {"dense", "bm25", "hybrid"}:
            raise ValueError("无效的检索方式")
        if (
            min(
                self.recall_k,
                self.rrf_k,
                self.reranker_batch_size,
                self.reranker_max_length,
            )
            < 1
        ):
            raise ValueError("召回数量、RRF 参数、批量和长度必须为正数")
        if not 1 <= self.max_queries <= 4:
            raise ValueError("max_queries 必须在 1 到 4 之间")
        if not 0 < self.bm25_k1 < float("inf") or not 0 <= self.bm25_b <= 1:
            raise ValueError("无效的 BM25 参数")
        if not self.reranker_model.strip() or not self.reranker_device.strip():
            raise ValueError("精排模型和设备不能为空")
