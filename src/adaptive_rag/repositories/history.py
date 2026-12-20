from sqlalchemy import JSON, BigInteger, CheckConstraint, ForeignKey, Index
from sqlalchemy.orm import Mapped
from sqlalchemy.orm import mapped_column as col

from .models import Base


class Conversation(Base):
    __tablename__ = "sessions"
    __table_args__ = (
        Index("ix_session_owner_updated", "user_id", "updated_at", "session_id"),
    )
    session_id: Mapped[str] = col(primary_key=True)
    user_id: Mapped[str]
    title: Mapped[str]
    summary: Mapped[str] = col(default="")
    summary_through_message_id: Mapped[int] = col(default=0)
    created_at: Mapped[int] = col(BigInteger)
    updated_at: Mapped[int] = col(BigInteger)


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role in ('user','assistant','receipt')"),
        Index("ix_history_order", "session_id", "message_id"),
    )
    message_id: Mapped[int] = col(primary_key=True, autoincrement=True)
    session_id: Mapped[str] = col(ForeignKey("sessions.session_id"))
    role: Mapped[str]
    content: Mapped[str]
    trace_id: Mapped[str]
    created_at: Mapped[int] = col(BigInteger)
    details: Mapped[dict] = col(JSON, default=dict)
    receipt_for: Mapped[str | None] = col(unique=True)
