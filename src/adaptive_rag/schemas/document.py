from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """One complete policy, retained before windowing and deduplication."""

    document_id: str
    source: str
    title: str
    category: str
    content: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A passage before retrieval. Source is relative to the knowledge directory."""

    document_id: str
    chunk_index: int
    source: str
    title: str
    category: str
    section: str
    content: str
    policy_version: str = "v1"
    parser: str = "markdown"
    page: int | None = None
    element_type: str = "text"
    table_html: str | None = None

    @property
    def chunk_id(self) -> str:
        return f"{self.document_id}_{self.chunk_index:02d}"

    @property
    def parent_id(self) -> str:
        return self.document_id

    @property
    def section_text(self) -> str:
        """Keep the closest heading, excluding the synthetic preamble label."""
        if self.section == "body":
            return self.content
        return f"{self.section}\n{self.content}"

    @property
    def retrieval_text(self) -> str:
        """Include the policy title once without rewriting the citable passage."""
        if self.section == self.title and self.section != "body":
            return self.section_text
        return f"{self.title}\n{self.section_text}"
