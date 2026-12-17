from pydantic import BaseModel, ConfigDict, Field, field_validator


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answer: str = Field(min_length=1)
    citation_chunk_ids: list[str]
    refused: bool

    @field_validator("answer")
    @classmethod
    def non_blank(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("空回答")
        return text.strip()
