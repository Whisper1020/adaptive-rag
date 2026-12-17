from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class LanguageModel(Protocol):
    async def generate(self, system: str, user: str) -> str: ...
