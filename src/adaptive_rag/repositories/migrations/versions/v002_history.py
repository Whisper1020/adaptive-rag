from alembic import op

from adaptive_rag.repositories.history import Conversation, Message

revision = "002_history"
down_revision = "001_demo"


def upgrade():
    for table in (Conversation.__table__, Message.__table__):
        table.create(op.get_bind(), checkfirst=True)


def downgrade():
    raise RuntimeError("不自动删除会话历史")
