# Day 15 — 2026-12-14（周一）FastAPI 路由 + 依赖注入

12-09 提前做。FastAPI 0.165.0 环境里已有，requirements.txt 已含 fastapi>=0.165。

## 做了什么

- 新增 `app/api.py`：三个路由 `GET /health`、`GET /news`（查询参数 limit/source）、`GET /news/{index}`（路径参数，越界 404）。
- 依赖注入两层：`get_settings`（配置，NEWS_PATH 环境变量可覆盖）→ `get_news_store`（NewsStore 读 Day 13 的 data/news.jsonl，用 Day 9 的 iter_jsonl 流式读）。路由函数只声明 `Depends(...)`，不碰文件路径。
- 新增 `tests/test_api.py` 6 个测试：用 `app.dependency_overrides` 把 store/settings 换成临时文件，测健康检查、列表、limit、source 过滤、limit=0 返回 422、单条与 404、文件不存在返回空列表不崩。
- 真实数据冒烟：/news total=160（Day 13 爬的真实资讯），前两条为 Hugging Face / MIT Technology Review。
- 全量离线测试 316/316（新增 6）。

## 核心概念

- 路由 = URL 路径 + 方法 → 函数。路径参数写在花括号里，查询参数是函数参数，类型标注决定自动校验（limit=0 直接 422，不用手写判断）。
- 依赖注入 = 函数声明“我需要什么”，框架负责造好塞进来。好处：测试时 override 换假的，业务代码一行不改；配置、数据库连接、鉴权都走这条路（Day 18 的 JWT 就是一个依赖）。
- 启动：`.venv/bin/uvicorn app.api:app --reload`，浏览器开 /docs 有自动生成的接口文档。

## 未推

Day 11–15 均未推 GitHub，等用户说推。下一步 Day 16：Pydantic 数据校验（给 /news 的返回定模型）。
