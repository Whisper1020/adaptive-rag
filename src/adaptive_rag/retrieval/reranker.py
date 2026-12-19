import numpy as np

from ..config import TextMode
from ..providers.reranker import PairScorer
from .base import Hit, index_text


def rerank(
    query: str, hits: list[Hit], scorer: PairScorer, mode: TextMode = "section"
) -> list[Hit]:
    """Return all scored candidates. The pipeline performs the only final cut."""
    if not hits:
        return []
    pairs = [(query, index_text(hit.chunk, mode)) for hit in hits]
    scores = np.asarray(scorer.score(pairs))
    if (
        scores.shape != (len(hits),)
        or scores.dtype.kind not in "iuf"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("精排分数数量、类型或数值异常")
    order = sorted(range(len(hits)), key=lambda i: float(scores[i]), reverse=True)
    return [
        Hit(hits[i].chunk, float(scores[i]), rank, "rerank")
        for rank, i in enumerate(order, 1)
    ]
