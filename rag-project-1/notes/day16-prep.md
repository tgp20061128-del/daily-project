# Day 16 — 2026-12-15 Pydantic 数据校验（12-09 提前做）

- app/api.py 新增模型：NewsItem（title 1-500 字、source 必填、url 校验器强制 http/https 开头）、NewsListResponse、NewsCreate。
- 新增 POST /news（201，response_model=NewsItem）：空标题、坏 URL、缺字段全部自动 422，业务代码零校验判断。持久化留 Day 17 数据库。
- tests/test_api.py 新增 POST 校验测试，全量 317/317。
- 核心：Pydantic = 用类型标注声明数据长什么样，框架负责拦坏数据；FastAPI 的请求/响应校验、/docs 文档、Agent 工具参数校验都是同一套机制（LLM 输出结构化 JSON 也靠它兜底）。
- 未推：Day 11-16。下一步 Day 17：SQL/SQLAlchemy。
