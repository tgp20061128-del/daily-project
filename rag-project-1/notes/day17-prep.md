# Day 17 — 2026-12-16 SQL/SQLAlchemy（12-09 提前做）

- 装 SQLAlchemy 2.1.10（requirements 已加）。新增 app/db.py：NewsRecord 表（url 唯一索引去重、source 索引）、make_engine（DATABASE_URL 环境变量，默认 sqlite:///data/news.db）、get_session 依赖（每请求一个 session，上下文管理器自动关）、upsert_news（按 url 去重）、list_news_db（按 published 倒序）。
- API 新增 POST /db/news（校验后落库、重复 url 不重复插）、GET /db/news（limit/source 过滤）。
- 踩坑记录：/news/db 会被先定义的 /news/{index} 抢匹配（index="db" 直接 422）——FastAPI 按定义顺序匹配路由，具体路径要放参数路径前面，或像这次改成 /db/news。面试常问。
- tests/test_db.py 2 个测试（upsert 去重、接口全流程），全量 319/319。
- 核心：ORM = 用 Python 类操作表，不拼 SQL 字符串；session 是事务边界；唯一约束把去重交给数据库，比应用层查一遍再插更可靠（并发下也不会重复）。
- 未推：Day 11-17。下一步 Day 18：JWT 鉴权+限流。
