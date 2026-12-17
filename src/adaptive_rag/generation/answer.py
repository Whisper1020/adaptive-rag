"""Validate the response against the precise evidence exposed to the model."""

from pydantic import ValidationError

from ..providers.base import LanguageModel
from ..retrieval.context import Context
from ..schemas.answer import Answer
from .prompts import SYSTEM, user_prompt


def abstain(reason: str) -> Answer:
    return Answer(answer=reason, citation_chunk_ids=[], refused=True)


async def generate_answer(model: LanguageModel, query: str, context: Context) -> Answer:
    if not context.evidence:
        return abstain("没有可用的政策证据，请补充信息或联系人工客服。")
    raw = await model.generate(SYSTEM, user_prompt(query, context.text))
    try:
        result = Answer.model_validate_json(raw)
    except ValidationError:
        return abstain("模型返回格式异常，暂时无法给出可靠回答。")
    allowed = {c.chunk_id for c in context.evidence}
    ids = list(dict.fromkeys(result.citation_chunk_ids))
    if (
        not set(ids) <= allowed
        or (result.refused and ids)
        or (not result.refused and not ids)
    ):
        return abstain("回答引用无法核对，请补充信息或联系人工客服。")
    return result.model_copy(update={"citation_chunk_ids": ids})
