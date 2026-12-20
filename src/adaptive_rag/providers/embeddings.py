"""Local BGE encoder shared by indexing and query time."""

import logging

import numpy as np

MODEL = "BAAI/bge-small-zh-v1.5"


class BGE:
    model_name = MODEL

    def __init__(
        self, *, offline: bool = False, device: str = "cpu", model_name: str = MODEL
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("请先安装 .[bge]") from exc
        self.model_name = model_name
        self.model = SentenceTransformer(
            model_name, device=device, local_files_only=offline
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        # Include the title and special tokens when checking the model limit.
        limit = self.model.max_seq_length
        lengths = self.model.tokenizer(
            texts, truncation=False, return_length=True, verbose=False
        )["length"]
        if any(n > limit for n in lengths):
            logging.getLogger(__name__).warning(
                "有文本超过 %d Token，编码时将截断，引用保留原文", limit
            )
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
