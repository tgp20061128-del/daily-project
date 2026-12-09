"""Day 18: JWT 鉴权 + 限流。密钥只从环境变量读，绝不写进代码。"""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

ALGORITHM = "HS256"
_bearer = HTTPBearer(auto_error=False)


def _secret() -> str:
    secret = os.environ.get("JWT_SECRET", "")
    if not secret:
        raise RuntimeError("JWT_SECRET env var is required")
    return secret


def create_token(subject: str, expires_minutes: int = 60) -> str:
    payload = {"sub": subject, "exp": datetime.now(timezone.utc) + timedelta(minutes=expires_minutes)}
    return jwt.encode(payload, _secret(), algorithm=ALGORITHM)


def require_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> str:
    """依赖：没带 token 或 token 无效/过期 -> 401。挂到路由上即完成鉴权。"""
    if creds is None:
        raise HTTPException(status_code=401, detail="missing bearer token")
    try:
        payload = jwt.decode(creds.credentials, _secret(), algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="invalid or expired token") from None
    return str(payload["sub"])


class RateLimiter:
    """滑动窗口限流：每 key 在 window 秒内最多 limit 次，超了 429。"""

    def __init__(self, limit: int = 60, window: float = 60.0) -> None:
        self.limit, self.window = limit, window
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        q = self._hits[key]
        while q and q[0] <= now - self.window:
            q.popleft()
        if len(q) >= self.limit:
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        q.append(now)


_limiter = RateLimiter()


def rate_limit(request: Request) -> None:
    _limiter.check(request.client.host if request.client else "unknown")
