"""Money in cents, timestamps in UTC Unix seconds."""

from enum import StrEnum

from sqlalchemy import JSON, CheckConstraint, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped
from sqlalchemy.orm import mapped_column as col


class Base(DeclarativeBase):
    pass


class OrderStatus(StrEnum):
    CREATED = "created"
    PAID = "paid"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"
    REFUNDING = "refunding"
    REFUNDED = "refunded"


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint("total_cents>=0"),
        CheckConstraint(
            "status in ('created','paid','shipped','delivered','cancelled','refunding','refunded')"
        ),
    )
    order_id: Mapped[str] = col(primary_key=True)
    user_id: Mapped[str] = col(index=True)
    status: Mapped[str]
    total_cents: Mapped[int]
    created_at: Mapped[int]
    paid_at: Mapped[int | None]
    shipped_at: Mapped[int | None]
    delivered_at: Mapped[int | None]
    tracking_no: Mapped[str | None] = col(unique=True)
    receiver_city: Mapped[str]


class Product(Base):
    __tablename__ = "products"
    __table_args__ = (CheckConstraint("price_cents>=0 AND inventory>=0"),)
    sku: Mapped[str] = col(primary_key=True)
    name: Mapped[str]
    category: Mapped[str]
    price_cents: Mapped[int]
    inventory: Mapped[int]
    tags: Mapped[str]
    description: Mapped[str]


class OrderItem(Base):
    __tablename__ = "order_items"
    __table_args__ = (CheckConstraint("quantity>0 AND unit_price_cents>=0"),)
    order_id: Mapped[str] = col(ForeignKey("orders.order_id"), primary_key=True)
    sku: Mapped[str] = col(ForeignKey("products.sku"), primary_key=True)
    name: Mapped[str]
    quantity: Mapped[int]
    unit_price_cents: Mapped[int]
    customized: Mapped[bool]


class Application:
    number: Mapped[str] = col(primary_key=True)
    order_id: Mapped[str] = col(ForeignKey("orders.order_id"), unique=True)
    status: Mapped[str] = col(
        CheckConstraint("status='requested'"), default="requested"
    )
    reason: Mapped[str]
    created_at: Mapped[int]


class Refund(Application, Base):
    __tablename__ = "refunds"


class Return(Application, Base):
    __tablename__ = "returns"


class PendingAction(Base):
    __tablename__ = "pending_actions"
    __table_args__ = (
        CheckConstraint(
            "status in ('pending','executed','rejected','expired','invalidated')"
        ),
    )
    action_id: Mapped[str] = col(primary_key=True)
    user_id: Mapped[str]
    session_id: Mapped[str]
    tool_name: Mapped[str]
    arguments: Mapped[dict] = col(JSON)
    fingerprint: Mapped[str]
    summary: Mapped[str]
    risk: Mapped[str]
    created_at: Mapped[int]
    expires_at: Mapped[int]
    status: Mapped[str]


class IdempotencyKey(Base):
    __tablename__ = "idempotency_keys"
    action_id: Mapped[str] = col(
        ForeignKey("pending_actions.action_id"), primary_key=True
    )
    user_id: Mapped[str]
    session_id: Mapped[str]
    fingerprint: Mapped[str]
    result: Mapped[dict] = col(JSON)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = col(primary_key=True)
    trace_id: Mapped[str]
    user_id: Mapped[str]
    session_id: Mapped[str]
    action_id: Mapped[str | None]
    tool_name: Mapped[str]
    object_id: Mapped[str | None]
    status: Mapped[str]
    confirmed: Mapped[bool]
    replayed: Mapped[bool]
    reason: Mapped[str | None]
    created_at: Mapped[int]
