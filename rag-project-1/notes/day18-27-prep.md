# Day 18-27 — 第 3 周收尾 + 第 4 周工程交付（12-09 提前做，用户要求一直做不用问）

## Day 18 JWT 鉴权+限流（12-17）
- app/auth.py：PyJWT 2.15.1，HS256，密钥只读 JWT_SECRET 环境变量（缺失直接报错，绝不硬编码）；require_user 依赖（无 token/无效/过期统一 401）；RateLimiter 滑动窗口（每 IP 60 次/分钟，超限 429，按 key 隔离）。
- GET /me 挂鉴权+限流。tests/test_auth.py 3 个测试。

## Day 19 整合 API v1（12-19）
- /api/v1/news 列表；POST /api/v1/news/import 需登录，把爬虫 JSONL 导入 DB 并按 url 去重，返回 imported/skipped。实测未登录 401、重复导入全 skipped。

## Day 20 API 设计笔记+第 3 周复盘（12-20）
- 设计要点：版本前缀 /api/v1 留升级空间；写操作要鉴权、读操作公开；校验在边界（Pydantic）不在业务层；去重交给 DB 唯一约束；具体路径放参数路径前面（Day 17 踩坑）。
- 第 3 周成果：路由→Pydantic→SQLAlchemy→JWT/限流→API v1，资讯从爬虫 JSONL 到可查询服务全链路打通。

## Day 21 Linux/Shell（12-21）
- scripts/healthcheck.sh：curl 重试 5 次探 /health，set -euo pipefail，退出码可被 cron/部署脚本判断。实测对真实 uvicorn 服务返回 healthy。

## Day 22 Docker（12-22）
- Dockerfile（python:3.12-slim，只装 API 依赖不装 torch 全家桶，镜像小）、docker-compose.yml（JWT_SECRET 强制从环境注入、data 卷挂载）、.dockerignore。
- 诚实记录：本 VM 无 docker，未能实际 build；Dockerfile 按标准写法，需在用户电脑或服务器上 `docker compose up --build` 验证。

## Day 23 pytest（12-23）
- 全量 323/323 离线通过；API/DB/Auth 均用 dependency_overrides + 临时 SQLite，不碰真实数据。

## Day 24 日志+README（12-24）
- 请求日志中间件（方法/路径/状态码/耗时）；README 新增 API 章节（启动、端点、Docker、健康检查）。

## Day 25 本地部署验证（12-25）
- 真实 uvicorn 启动冒烟：/health ok、/api/v1/news 正常返回、日志中间件生效。免费服务器部署等用户账号就绪（Azure 仍待用户注册）。

## Day 26 整合（12-26）
- 爬虫（Day 13）→ JSONL → import 入库 → API v1 查询 → JWT 保护写操作 → Docker 打包 → 健康检查，全链路闭环。

## Day 27 阶段复盘（12-27）
- 3 分钟演示脚本要点：①爬 5 源资讯去重 ②API 查询/导入（展示 401→带 token 成功）③/docs 自动文档 ④323 测试。录视频需用户本人出镜操作，未代录。
- 未推：Day 11-27 全部。下一步第 5 周数学与数据（12-28 起：线代/概率/numpy/pandas）。
