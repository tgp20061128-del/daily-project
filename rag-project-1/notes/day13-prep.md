# Day 13 — 2026-12-12（周六）第 2 周整合：异步爬取 AI 资讯并去重

来源：12 周每日计划表第 2 周整合日（5h，产出标准：项目整合提交 + 可运行版本）。12-08 提前做（Day 11/12 同日完成，用户连续说继续）。

## 产出（已完成，2026-12-08）

新建 `app/news_crawl.py`，把第 2 周四个工具串成一条流水线：

- Day 10 `run_concurrent`：5 个资讯源并发抓取（Semaphore 限 5），单源失败只进 errors 列表、不拖垮整批。
- Day 9 `iter_jsonl`：流式读历史 `data/news.jsonl` 做跨运行去重，不整文件进内存。
- Day 11 `atomic_write_text` + `TimedBlock` + `temporary_env`：结果原子落盘、整轮计时；httpx 构造时局部清理 NO_PROXY。
- 去重双键：canonical URL（去 www/追踪参数/尾斜杠/锚点）或归一化标题（大小写标点折叠），先到先得，源按权威排序所以保留权威源那份。

资讯源（实测全部 200）：arXiv cs.AI、OpenAI、Google DeepMind、Hugging Face、MIT Technology Review。RSS 2.0 + Atom 双格式用标准库 XML 解析，无新依赖。每源默认只取最新 50 条（HF 一次给 930 条历史，不截断文件会爆）。

入口：`python -m app.news_crawl`（可 `--out` / `--limit`），输出 JSONL 按发布时间倒序：title/url/source/published/summary。

## 实测数字（2026-12-08 真实抓取）

- 第一轮：arXiv 0 条（当日 feed 为空）、DeepMind 100→截 50、HF 930→截 50、MIT 10、OpenAI 首轮超时（21 秒，错误被隔离、其余源照常落盘，总 1040 条未截断版）；加截断和错误类型名后重跑：160 条（50+50+50+10+0），OpenAI 恢复。
- 第二轮紧接着重跑：history 160 + fresh 0 = 160，跨运行去重实测有效。
- 最新一条：2026-12-08 Hugging Face《Post-quantum SSH on the Hub》。

## 踩坑记录（面试可讲）

httpx 构造 AsyncClient 时解析 NO_PROXY，这台机器的 NO_PROXY 含裸 IPv6（`fd8b:...::1`）和方括号形 `[::1]`，httpx 都读成 host:port 抛 InvalidURL；实测裸 `::1` 能过、方括号形不能。修法：`contexts.sanitized_no_proxy()` 清理 + `temporary_env` 只在构造瞬间替换、事后恢复进程环境。`AsyncChatClient`（Day 10）有同一个潜伏 bug（无 transport 时构造即崩），本次一并修了。retrieval.py 里旧的 `_sanitize_no_proxy_for_httpx` 保留了 `[::1]`，同样有问题，但它只在 Chroma 下载路径用、模型已缓存，未动——记录在此，下次碰到再统一。

## 测试

- 新增 `tests/test_news_crawl.py` 11 个（MockTransport 假源：RSS/Atom 解析、双键去重、死源隔离、历史合并排序）+ `test_contexts.py` 新增 sanitized_no_proxy 2 个。
- 全量离线 **310 passed**（297 + 13），39.49 秒；假裁判文件哈希未变。

## 状态

- Day 11+12+13 均未推 GitHub，用户说推时一起推。新增/改动：app/contexts.py、app/news_crawl.py、app/evaluate.py、app/ragas_eval.py、app/ingest.py、app/async_client.py、tests/test_contexts.py、tests/test_news_crawl.py、day11/12/13 笔记、python-bagu.md。data/news.jsonl 是运行产物（160 条），推不推由用户定，默认建议不推数据文件。
- 下一步计划表：12-13（周日）论文入门 Attention 摘要+引言 + 周复盘；12-14 起第 3 周 FastAPI 后端。
