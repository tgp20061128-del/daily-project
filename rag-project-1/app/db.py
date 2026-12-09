"""Day 17: SQLAlchemy + SQLite. JSONL 是爬虫落盘，数据库是 API 的正式存储。"""
from __future__ import annotations

import os
from collections.abc import Iterator

from sqlalchemy import String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class NewsRecord(Base):
    __tablename__ = "news"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(500))
    url: Mapped[str] = mapped_column(String(1000), unique=True, index=True)
    source: Mapped[str] = mapped_column(String(100), index=True)
    published: Mapped[str] = mapped_column(String(50), default="")
    summary: Mapped[str] = mapped_column(String(2000), default="")


def make_engine(url: str | None = None):
    url = url or os.environ.get("DATABASE_URL", "sqlite:///data/news.db")
    engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
    Base.metadata.create_all(engine)
    return engine


_engine = None
_Session: sessionmaker[Session] | None = None


def get_session() -> Iterator[Session]:
    """依赖：每请求一个 session，用完自动关（Day 11 上下文管理器的应用）。"""
    global _engine, _Session
    if _Session is None:
        _engine = make_engine()
        _Session = sessionmaker(bind=_engine)
    with _Session() as session:
        yield session


def upsert_news(session: Session, item: dict) -> NewsRecord:
    """按 url 去重插入：已存在就返回旧的（爬虫重复跑不产生重复行）。"""
    existing = session.scalar(select(NewsRecord).where(NewsRecord.url == item["url"]))
    if existing:
        return existing
    record = NewsRecord(**{k: item.get(k, "") for k in ("title", "url", "source", "published", "summary")})
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def list_news_db(session: Session, limit: int = 20, source: str | None = None) -> list[NewsRecord]:
    stmt = select(NewsRecord).order_by(NewsRecord.published.desc(), NewsRecord.id.desc()).limit(limit)
    if source:
        stmt = stmt.where(NewsRecord.source == source)
    return list(session.scalars(stmt))
