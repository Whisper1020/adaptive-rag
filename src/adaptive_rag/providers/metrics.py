"""Per-node call telemetry. Never store keys, exception text or raw model replies."""

from dataclasses import dataclass, field
from time import perf_counter

from .base import LanguageModel
from .openai import request_tokens


@dataclass
class Calls:
    model: LanguageModel | None
    records: list[dict] = field(default_factory=list)

    def at(self, stage: str):
        if self.model is None:
            return None
        return Measured(self.model, stage, self.records)


@dataclass
class Measured:
    model: LanguageModel
    stage: str
    records: list[dict]

    @property
    def model_name(self):
        return getattr(self.model, "model_name", type(self.model).__name__)

    async def generate(self, system: str, user: str) -> str:
        start = perf_counter()
        marker = request_tokens.set(None)
        item = dict(stage=self.stage, model=self.model_name, success=False)
        try:
            raw = await self.model.generate(system, user)
            item["success"] = True
            return raw
        except Exception as exc:
            item["error"] = type(exc).__name__
            raise
        finally:
            item.update(tokens=request_tokens.get(), ms=(perf_counter() - start) * 1000)
            request_tokens.reset(marker)
            self.records.append(item)


def usage(records):
    known = [c["tokens"] for c in records if c["tokens"] is not None]
    return dict(
        requests=len(records),
        success=sum(c["success"] for c in records),
        failed=sum(not c["success"] for c in records),
        known_tokens=sum(known) if known else None,
        unknown_usage=len(records) - len(known),
    )
