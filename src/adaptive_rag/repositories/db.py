import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import URL, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from .models import Order, OrderItem, Product, Refund


async def seed(s):
    """Insert missing demo rows only. Never reset an existing order."""
    products = [
        (
            "SKU-HEADSET",
            "降噪耳机 Pro",
            "数码配件",
            29900,
            42,
            "耳机 降噪",
            "主动降噪耳机",
        ),
        (
            "SKU-MUG-CUSTOM",
            "定制马克杯",
            "家居百货",
            3900,
            200,
            "杯子 定制",
            "支持定制图案",
        ),
        ("SKU-TEE", "纯棉 T 恤", "服饰", 7900, 0, "T恤 短袖", "纯棉短袖"),
    ]
    for sku, name, cat, price, stock, tags, desc in products:
        if not await s.get(Product, sku):
            s.add(
                Product(
                    sku=sku,
                    name=name,
                    category=cat,
                    price_cents=price,
                    inventory=stock,
                    tags=tags,
                    description=desc,
                )
            )
    await s.flush()
    for i, (idx, status) in enumerate(
        [
            (0, "shipped"),
            (1, "delivered"),
            (2, "paid"),
            (0, "created"),
            (0, "cancelled"),
            (1, "refunding"),
            (0, "paid"),
        ],
        1,
    ):
        oid = f"ORD{10000 + i}"
        if await s.get(Order, oid):
            continue
        sku, name, _, price, *_ = products[idx]
        t = 1780272000 + i * 3600
        sent = status in ("shipped", "delivered")
        s.add(
            Order(
                order_id=oid,
                user_id="u_other" if i == 7 else "u_demo",
                status=status,
                total_cents=price,
                created_at=t,
                paid_at=t + 100 if status not in ("created", "cancelled") else None,
                shipped_at=t + 7200 if sent else None,
                delivered_at=t + 86400 if status == "delivered" else None,
                tracking_no=f"DEMO{i:05}" if sent else None,
                receiver_city="杭州",
            )
        )
        await s.flush()
        s.add(
            OrderItem(
                order_id=oid,
                sku=sku,
                name=name,
                quantity=1,
                unit_price_cents=price,
                customized=idx == 1,
            )
        )
        if status == "refunding":
            s.add(
                Refund(
                    number="RF-DEMO", order_id=oid, reason="演示", created_at=t + 200
                )
            )


def upgrade(connection):
    cfg = Config()
    cfg.set_main_option(
        "script_location",
        str(Path(__file__).with_name("migrations")).replace("%", "%%"),
    )
    cfg.attributes["connection"] = connection
    command.upgrade(cfg, "head")


class Database:
    def __init__(self, path):
        self.url = (
            make_url(str(path))
            if "://" in str(path)
            else URL.create("sqlite+aiosqlite", database=str(path))
        )
        self.sqlite = self.url.drivername == "sqlite+aiosqlite"
        if not self.sqlite and self.url.drivername != "postgresql+asyncpg":
            raise ValueError("仅支持 sqlite+aiosqlite 或 postgresql+asyncpg")
        self.path = Path(self.url.database) if self.sqlite else None
        options = {"pool_pre_ping": True, "connect_args": {"timeout": 5}}
        if self.sqlite:
            options = {"connect_args": {"timeout": 10}}
            if self.url.database != ":memory:":
                options["poolclass"] = NullPool
        self.engine = create_async_engine(self.url, **options)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)
        self.ready = False
        self.lock = asyncio.Lock()

        if not self.sqlite:
            return

        @event.listens_for(self.engine.sync_engine, "connect")
        def foreign_keys(conn, _):
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    async def initialize(self):
        async with self.lock:
            if self.ready:
                return
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            async with self.engine.begin() as conn:
                if self.sqlite:
                    await conn.exec_driver_sql("BEGIN IMMEDIATE")
                else:
                    await conn.execute(text("SELECT pg_advisory_xact_lock(57430251)"))
                await conn.run_sync(upgrade)
                async with self.sessions(bind=conn) as session:
                    await seed(session)
                    await session.commit()
            self.ready = True

    @asynccontextmanager
    async def transaction(self):
        async with self.sessions.begin() as session:
            # Reserve the writer slot before checking pending or idempotency rows.
            if self.sqlite:
                await session.execute(text("BEGIN IMMEDIATE"))
            yield session

    async def close(self):
        await self.engine.dispose()

    async def __aenter__(self):
        await self.initialize()
        return self

    async def __aexit__(self, *exc):
        await self.close()
