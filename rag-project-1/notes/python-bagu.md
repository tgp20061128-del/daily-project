# Python 八股整理（Day 12，2026-12-08 提前整理）

范围：第 1–2 周学过的内容（工程化 + 进阶）。格式固定：**一句话答**（面试先说这句）→ 本项目真实例子（追问时甩出来）→ 追问点。背结论没用，能指着自己代码讲才是竞争力。

## 1. 装饰器原理？

一句话：装饰器是接收函数、返回新函数的高阶函数，`@deco` 就是 `f = deco(f)`；带参数的装饰器多一层，先接收参数再接收函数。
项目例子：`app/decorators.py` 三个参数化装饰器 retry/timed/memoize，分别接在 groq 客户端重试、检索 search、查询改写上；都用了 `functools.wraps` 保留原函数名和签名。
追问点：不用 wraps 会怎样（`__name__` 变成 wrapper，日志和调试全乱）；闭包为什么能记住参数（自由变量被 cell 捕获，函数返回后不释放）。

## 2. 闭包是什么？有什么坑？

一句话：内层函数引用外层函数的变量，外层返回后变量仍存活。
项目例子：retry 的 max_retries/delay 就是被闭包捕获的配置。
追问点：循环里建闭包全绑最后一个值（晚绑定），解法是默认参数 `lambda x=i: x`；修改外层变量要 `nonlocal`。

## 3. 生成器和迭代器区别？yield 干了什么？

一句话：迭代器是实现 `__iter__/__next__` 的对象；生成器是含 yield 的函数调用后返回的特殊迭代器，yield 暂停并保存现场，下次 next 从暂停处继续。
项目例子：`app/streaming.py` 的 iter_jsonl 流式读大文件（一行一行产出，不整文件进内存）、batched 分批迭代器接 Chroma 每 500 条写入。
追问点：生成器只能遍历一次（耗尽即空）；`yield from` 委托子生成器；列表推导 vs 生成器表达式的内存差。

## 4. asyncio 为什么快？和多线程区别？

一句话：asyncio 是单线程事件循环，await 时让出控制权去跑别的协程，适合 IO 密集；多线程受 GIL 限制，CPU 密集帮不上忙，IO 密集能用但切换和同步更重。
项目例子：`app/async_client.py` 的 AsyncChatClient + run_concurrent（Semaphore 限并发、单任务失败不拖垮整批）；重试等待用 `asyncio.sleep`，用 `time.sleep` 会卡死整个事件循环。
追问点：GIL 是什么（同一时刻只有一个线程执行字节码；IO 等待时释放，所以多线程对 IO 仍有效）；CPU 密集用多进程；协程里调同步阻塞函数怎么救（`run_in_executor`）。

## 5. 上下文管理器原理？__exit__ 返回值？

一句话：`with` 调用 `__enter__` 进入、`__exit__` 收尾，出异常也保证收尾；`__exit__` 返回 True 吞异常，False/None 让异常继续抛。
项目例子：`app/contexts.py` 的 atomic_write_text（临时文件+原子替换，崩了不写坏旧结果）、TimedBlock（类写法，不吞异常）；AsyncChatClient 的 `async with`。
追问点：@contextmanager 的 yield 前后分别对应 enter/exit；为什么收尾代码要放 finally。

## 6. 异常链：raise ... from e 和不写有什么区别？

一句话：`from e` 把原始异常挂到 `__cause__`（显式链）；不写时 Python 自动挂 `__context__`（隐式链）；`from None` 切断链。
项目例子：所有 LLM 客户端把 URLError/KeyError 转成 LLMConnectionError/LLMResponseFormatError 时都 `from e`，排查时能看到原始原因；Day 11 用测试钉死 `__cause__` 类型。
追问点：为什么不用裸 `except:`（会吞 KeyboardInterrupt/SystemExit）；自定义异常为什么继承 Exception 不继承 BaseException。

## 7. 类型注解有什么用？运行时检查吗？

一句话：注解不做运行时强制检查，是给人看的契约 + 给工具（mypy/IDE）静态检查用的。
项目例子：app 内 151 个函数全注解；Day 6 把 5 处 Any 收紧（ChatClient Protocol、Callable），剩 2 处有意保留并注明原因。
追问点：Protocol 是结构化类型（鸭子类型静态版，不用继承）；`X | None` 和 Optional 等价；dataclass 解决什么（自动生成 __init__/__eq__/__repr__，LLMConfig 在用）。

## 8. 可变默认参数的坑？

一句话：默认参数在函数定义时只求值一次，`def f(a=[])` 所有调用共享同一个 list。
项目例子：本项目函数默认参数只用 None/不可变值，容器默认一律 `None` 再在函数内新建。
追问点：同类坑还有类属性是可变对象被所有实例共享。

## 9. is 和 == 区别？深拷贝浅拷贝？

一句话：`is` 比身份（同一对象），`==` 比值；浅拷贝只复制外层、内层共享，深拷贝递归全复制。
项目例子：判 None 用 `is None`；评测结果 dict 嵌套结构传递时注意别共享内层 list 被后续模式改掉。
追问点：小整数缓存（-5~256）让 `is` 偶然为真，不能依赖；copy.copy vs copy.deepcopy 的代价。

## 10. *args / **kwargs？

一句话：*args 收多余位置参数成 tuple，**kwargs 收多余关键字参数成 dict；调用时反过来是解包。
项目例子：装饰器 wrapper 用 `*args, **kwargs` 透传任意签名；temporary_env 用 **overrides 收任意环境变量名。
追问点：参数顺序（位置、*args、仅关键字、**kwargs）；`*` 单独出现表示后面全是仅关键字参数。

## 11. list / tuple / dict / set 底层？

一句话：list 动态数组（尾部 append 摊还 O(1)，中间插入 O(n)）；tuple 不可变可哈希；dict 哈希表（3.7+ 保插入序）；set 哈希表只存 key。
项目例子：检索结果用 list 保序、去重用 set、qa 按 id 索引用 dict（by_id）。
追问点：为什么 dict 保序了还要 OrderedDict（相等语义不同）；哈希冲突怎么处理（开放寻址）。

## 12. 为什么用 logging 不用 print？

一句话：logging 有级别、格式、输出去向可配，生产环境能关 DEBUG 只留 WARNING 以上；print 没法分级和关闭。
项目例子：Day 1–2 重构把 print 全换 logging，评测日志带模式名和指标。
追问点：logger 按模块 `getLogger(__name__)` 的好处（层级传播、按模块调级别）。

## 13. venv / uv 解决什么？

一句话：虚拟环境隔离项目依赖版本，requirements/pyproject 锁定可复现；uv 是更快的包管理+环境工具。
项目例子：rag-project-1 用 .venv；uv 已在副本验证（pyproject+uv.lock、214 测试全绿），主项目未迁移、等决定。
追问点：为什么不能全装系统 Python（版本冲突）；锁文件 lock 的作用。

## 14. __name__ == "__main__" 干什么？

一句话：区分“被当脚本运行”和“被 import”：直接运行时 `__name__` 是 `"__main__"`，被导入时是模块名，入口代码放这块里 import 时不执行。
项目例子：evaluate/ingest/ragas_eval 的 CLI 入口都在这块里，测试 import 它们不会误跑评测。
追问点：相对导入和绝对导入；循环导入怎么破（延迟导入/拆模块）。

## 15. 推导式和 lambda？

一句话：推导式是生成 list/dict/set 的简洁写法，可读性好时用；lambda 是匿名小函数，复杂逻辑别塞 lambda。
项目例子：检索融合、结果组装大量推导式；排序 key 用 lambda 取分数。
追问点：推导式里变量作用域（Python3 不泄漏）；map/filter vs 推导式（推导式更 Pythonic）。
