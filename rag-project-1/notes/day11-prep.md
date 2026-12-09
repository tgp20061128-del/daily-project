# Day 11 — 2026-12-10（周四）第 2 周 Python 进阶：上下文管理器 + 异常链

来源：12 周每日计划表，第 2 周第 4 天。Day 9（生成器）和 Day 10（asyncio）已于 12-07 提前做完并推送（435293a），所以 12-08 用户说“继续做项目”时直接做 Day 11，提前两天。

## 核心概念（一眼看懂）

上下文管理器 = 进入时做准备、退出时做收尾，中间出异常也保证收尾。两种写法：

- 类写法：定义 `__enter__` / `__exit__`。`__exit__` 返回 False 表示不吞异常（只观察）；返回 True 才会把异常压下去，一般不要。
- `@contextmanager` 写法：一个生成器函数，`yield` 之前是进入，`yield` 之后（放 finally 里）是退出。Day 9 的生成器在这里复用。

异常链 = 转换异常时保留原始原因：`raise NewError(...) from e`。原始异常挂在新异常的 `__cause__` 上，traceback 会显示 "The above exception was the direct cause of..."。不写 `from e` 时 Python 也会自动挂 `__context__`（隐式链），但显式 `from e` 语义更清楚；`from None` 是故意切断链（原始错误与用户无关时才用）。本项目所有客户端早就统一用 `raise ... from e`，本次用测试把这个契约钉死。

## 今日产出（已完成，2026-12-08）

1. ✅ 新建 `app/contexts.py`，三个工具（两种写法都覆盖）：
   - `atomic_write_text(path)`（@contextmanager）：先写同目录临时文件，成功才 `os.replace` 原子替换目标；中途异常则删临时文件、原文件原封不动，原始异常原样抛出（清理失败才链式包装）。`atomic_write_json_text` 是一次性便捷封装。
   - `temporary_env(**overrides)`（@contextmanager）：块内设置/删除（None）环境变量，退出精确恢复——原来没有的删掉，原来有的还原，出异常也恢复。
   - `TimedBlock(name)`（类写法）：`__enter__` 记时，`__exit__` 记录 `.elapsed`、`.failed` 并打日志，返回 False 不吞异常。是 Day 8 `timed` 装饰器的块版本。
2. ✅ 接进真实代码（不是写了不用）：
   - 原子写接了全部 4 处结果/索引写入：`evaluate.py` 结果、`ragas_eval.py` 两处（每模式落盘 + 答案指标落盘）、`ingest.py` 索引。评测中途崩溃不再留下半截 JSON，旧结果不会被写坏——直接保护 12-05 那批 80/80 评测结果这类资产。
   - `TimedBlock` 接进 `ragas_eval._run_mode_setting`，每个模式评分计时打日志。
   - `AsyncChatClient` 的 `async with`（Day 10 已有）补了关闭行为测试。
3. ✅ 新测试 `tests/test_contexts.py`，13 个：原子写新建/替换/异常保原文件且无临时残留/异常原样传播；temporary_env 设置恢复/新增删除/None 删除/异常恢复；TimedBlock 计时日志/不吞异常且标记 failed；异常链契约（同步客户端 KeyError、异步客户端 IndexError 都挂在 `__cause__` 上）；async with 关闭自有 client。
4. ✅ 全量离线测试 **297 passed**（284 原有 + 13 新），51.14 秒；唯一警告仍是既有 jieba 弃用警告。假裁判文件 `eval/results_ragas_answers.json` 哈希复核未变（9cce54b4…）。

## 不做的事

- 不改 RAG 评测调用策略（K15），等用户选。
- 未推送 GitHub，等用户说推（改动文件：app/contexts.py 新增、app/evaluate.py、app/ragas_eval.py、app/ingest.py、tests/test_contexts.py 新增）。

## 下一步（计划表）

- 12-11（周五）：LeetCode 周中复盘 + Python 八股整理。
- 12-12（周六）：整合——异步爬取 AI 资讯并去重（用 Day 10 的 achat_many/run_concurrent）。
- 12-13（周日）：论文入门，读 Attention 摘要+引言 + 周复盘。
