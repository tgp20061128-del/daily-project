"""Day 15: FastAPI routing + dependency injection.

把 Day 13 爬的 data/news.jsonl 做成 HTTP API 的第一步（整合日做成 API v1）。
本日只练两件事：
1. 路由：路径参数 / 查询参数 / 状态码
2. 依赖注入 Depends：配置和数据存储都通过依赖拿，测试时可 override 替换，
   不用改业务代码、不用连真实文件。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query

from app.streaming import iter_jsonl

DEFAULT_NEWS_PATH = "data/news.jsonl"


@dataclass(frozen=True)
class Settings:
    news_path: str = DEFAULT_NEWS_PATH
    default_limit: int = 20
    max_limit: int = 100


def get_settings() -> Settings:
    """依赖：配置。环境变量 NEWS_PATH 可覆盖，测试时用 dependency_overrides 换掉。"""
    return Settings(news_path=os.environ.get("NEWS_PATH", DEFAULT_NEWS_PATH))


class NewsStore:
    """依赖：资讯存储。只负责读 JSONL，路由层不碰文件路径。"""

    def __init__(self, path: str) -> None:
        self.path = Path(path)

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return list(iter_jsonl(self.path))


def get_news_store(settings: Settings = Depends(get_settings)) -> NewsStore:
    """依赖链：store 依赖 settings，FastAPI 自动按顺序解析。"""
    return NewsStore(settings.news_path)


app = FastAPI(title="AI News API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/news")
def list_news(
    limit: int | None = Query(default=None, ge=1),
    source: str | None = Query(default=None),
    store: NewsStore = Depends(get_news_store),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    items = store.load()
    if source:
        items = [it for it in items if it.get("source") == source]
    effective = min(limit or settings.default_limit, settings.max_limit)
    return {"total": len(items), "items": items[:effective]}


@app.get("/news/{index}")
def get_news_item(
    index: int,
    store: NewsStore = Depends(get_news_store),
) -> dict[str, Any]:
    items = store.load()
    if index < 0 or index >= len(items):
        raise HTTPException(status_code=404, detail="news item not found")
    return items[index]


# ---- Day 16: Pydantic models ----
from pydantic import BaseModel, Field, field_validator


class NewsItem(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    url: str
    source: str = Field(min_length=1, max_length=100)
    published: str = ""
    summary: str = ""

    @field_validator("url")
    @classmethod
    def url_must_be_http(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")
        return v


class NewsListResponse(BaseModel):
    total: int
    items: list[NewsItem]


class NewsCreate(NewsItem):
    """POST 入参：同 NewsItem，校验自动生效（空标题/坏 URL 直接 422）。"""


@app.post("/news", status_code=201, response_model=NewsItem)
def create_news(payload: NewsCreate) -> NewsItem:
    """校验通过才进到这里；持久化留到 Day 17 数据库。"""
    return NewsItem(**payload.model_dump())


# ---- Day 17: DB-backed endpoints ----
from sqlalchemy.orm import Session

from app.db import get_session, list_news_db, upsert_news


@app.post("/db/news", status_code=201, response_model=NewsItem)
def create_news_db(payload: NewsCreate, session: Session = Depends(get_session)) -> NewsItem:
    record = upsert_news(session, payload.model_dump())
    return NewsItem(title=record.title, url=record.url, source=record.source,
                    published=record.published, summary=record.summary)


@app.get("/db/news", response_model=NewsListResponse)
def list_news_from_db(limit: int = Query(default=20, ge=1, le=100),
                      source: str | None = None,
                      session: Session = Depends(get_session)) -> NewsListResponse:
    records = list_news_db(session, limit=limit, source=source)
    return NewsListResponse(total=len(records), items=[
        NewsItem(title=r.title, url=r.url, source=r.source, published=r.published, summary=r.summary)
        for r in records])


# ---- Day 18: protected endpoint ----
from app.auth import rate_limit, require_user


@app.get("/me", dependencies=[Depends(rate_limit)])
def me(user: str = Depends(require_user)) -> dict[str, str]:
    return {"user": user}


# ---- Day 19: API v1 integration ----
from fastapi import APIRouter

from app.db import upsert_news as _upsert

v1 = APIRouter(prefix="/api/v1", tags=["v1"])


@v1.get("/news", response_model=NewsListResponse)
def v1_list_news(limit: int = Query(default=20, ge=1, le=100), source: str | None = None,
                 session: Session = Depends(get_session)) -> NewsListResponse:
    records = list_news_db(session, limit=limit, source=source)
    return NewsListResponse(total=len(records), items=[
        NewsItem(title=r.title, url=r.url, source=r.source, published=r.published, summary=r.summary)
        for r in records])


@v1.post("/news/import", dependencies=[Depends(rate_limit)])
def v1_import_news(store: NewsStore = Depends(get_news_store),
                   session: Session = Depends(get_session),
                   user: str = Depends(require_user)) -> dict[str, int]:
    """把爬虫落盘的 JSONL 导入数据库（需登录），url 去重，返回导入/跳过数。"""
    imported = skipped = 0
    before = {r.url for r in list_news_db(session, limit=100000)}
    for item in store.load():
        if item.get("url") in before:
            skipped += 1
            continue
        _upsert(session, item)
        imported += 1
    return {"imported": imported, "skipped": skipped}


app.include_router(v1)


# ---- Day 24: request logging middleware ----
import logging as _logging
import time as _time

from fastapi import Request as _Request

_logger = _logging.getLogger("api")


@app.middleware("http")
async def log_requests(request: _Request, call_next):
    start = _time.monotonic()
    response = await call_next(request)
    _logger.info("%s %s -> %s (%.1fms)", request.method, request.url.path,
                 response.status_code, (_time.monotonic() - start) * 1000)
    return response


# ---- Week 6 Day 41: ML model as API ----
import pickle as _pickle
from pathlib import Path as _Path

_clf = None


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.post("/api/v1/predict/source", dependencies=[Depends(rate_limit)])
def predict_source(payload: PredictRequest) -> dict[str, Any]:
    """用标题/摘要预测资讯来源（TF-IDF + 逻辑回归，5 折 CV 0.781）。"""
    global _clf
    if _clf is None:
        model_path = _Path("data/source_clf.pkl")
        if not model_path.exists():
            raise HTTPException(status_code=503, detail="model not trained yet")
        with model_path.open("rb") as f:
            _clf = _pickle.load(f)
    proba = _clf.predict_proba([payload.text])[0]
    best = int(proba.argmax())
    return {"source": str(_clf.classes_[best]), "confidence": round(float(proba[best]), 3)}
