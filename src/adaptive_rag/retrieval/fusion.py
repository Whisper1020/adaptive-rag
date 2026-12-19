from dataclasses import replace

from .base import Hit


def reciprocal_rank_fusion(lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Each source votes once per ID. Ties preserve first encounter."""
    if k <= 0:
        raise ValueError("rrf_k 必须大于零")
    first: dict[str, Hit] = {}
    scores: dict[str, float] = {}
    for hits in lists:
        seen = set()
        for hit in hits:
            key = hit.chunk.chunk_id
            if key in seen:
                continue
            seen.add(key)
            first.setdefault(key, hit)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + hit.rank)
    return [
        Hit(first[key].chunk, scores[key], i, "rrf")
        for i, key in enumerate(sorted(scores, key=scores.get, reverse=True), 1)
    ]


def merge_queries(batches: list[list[Hit]]) -> tuple[list[Hit], dict[str, list[int]]]:
    """Query order, then rank order. No cross-query score comparison."""
    merged = []
    origins: dict[str, list[int]] = {}
    for number, hits in enumerate(batches, 1):
        for hit in hits:
            key = hit.chunk.chunk_id
            if key not in origins:
                merged.append(replace(hit, rank=len(merged) + 1))
                origins[key] = []
            if number not in origins[key]:
                origins[key].append(number)
    return merged, origins
