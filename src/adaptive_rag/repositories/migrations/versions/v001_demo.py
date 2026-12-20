"""Adopt an existing Phase 4 database without replacing any business rows."""

from alembic import op

from adaptive_rag.repositories.models import Base

revision = "001_demo"
down_revision = None


def upgrade():
    tables = [
        "products",
        "orders",
        "order_items",
        "refunds",
        "returns",
        "pending_actions",
        "idempotency_keys",
        "audit_logs",
    ]
    Base.metadata.create_all(
        op.get_bind(), tables=[Base.metadata.tables[t] for t in tables], checkfirst=True
    )


def downgrade():
    raise RuntimeError("演示库不自动删除业务表")
