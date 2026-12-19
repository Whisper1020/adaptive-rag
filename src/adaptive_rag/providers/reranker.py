"""Local pair scoring, independent of the embedding model."""

from threading import Lock
from time import perf_counter
from typing import Protocol

from ..config import Settings


class PairScorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class CrossEncoderScorer:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.load_ms = 0.0
        self._lock = Lock()

    def load(self):
        with self._lock:
            if self.model is None:
                start = perf_counter()
                from sentence_transformers import CrossEncoder

                s = self.settings
                self.model = CrossEncoder(
                    s.reranker_model,
                    device=s.reranker_device,
                    max_length=s.reranker_max_length,
                    local_files_only=s.offline,
                )
                self.load_ms = (perf_counter() - start) * 1000
            return self.model

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        return (
            self.load()
            .predict(
                pairs,
                batch_size=self.settings.reranker_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            .tolist()
        )
