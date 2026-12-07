"""通用装饰器：重试、计时、缓存（Day 8 手写，装饰器与闭包）。

三个装饰器都是**参数化装饰器**，结构一律是三层嵌套：

    外层 ``retry(...)`` 收装饰器参数，返回装饰器；
    中层 ``decorator(func)`` 收被装饰的函数，返回包装器；
    内层 ``wrapper(*args, **kwargs)`` 真正执行，并在闭包里捕获外层
    的参数（重试次数、退避系数、缓存表……）——这就是闭包：内层函数
    记住了定义时外层作用域里的变量，函数返回后那些变量还活着。

``functools.wraps`` 让包装器冒充原函数（``__name__``、``__doc__``
不变），所以被装饰的函数在日志、测试、类型检查里还是它自己。

三个装饰器的分工（各解决项目里一个真实问题）：
- ``retry``：Groq / 中转这类不稳定接口的重试（429、断连），指数退避。
- ``timed``：检索 / 生成步骤测耗时，走 logging，不改返回值。
- ``memoize``：纯函数的记忆化（重复的查询改写、重复的嵌入调用）。
"""
from __future__ import annotations

import logging
import time
from collections import OrderedDict
from functools import wraps
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


def retry(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    max_delay: float = 30.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    retry_on: Callable[[BaseException, int], bool] | None = None,
    wait_for: Callable[[BaseException, int], float] | None = None,
    logger: logging.Logger | None = None,
) -> Callable[[F], F]:
    """失败重试：指定异常才重试，等待时间指数退避。

    原理：闭包记住重试参数；包装器循环调用原函数，捕获到 ``exceptions``
    里的异常就睡一觉再试，直到次数用完才把最后一次异常原样抛出去。

    - ``max_retries``：第一次失败后最多再试几次（3 = 一共最多 4 次调用）。
    - ``delay`` / ``backoff`` / ``max_delay``：第 n 次重试前等待
      ``min(delay * backoff**n, max_delay)`` 秒（n 从 0 数）。
    - ``exceptions``：只重试这些异常类型，其他的直接抛（比如参数错了
      重试也没用）。
    - ``retry_on(exc, attempt)``：可选的二次判断，返回 False 就不重试
      直接抛——比如 HTTP 错误里只重试 429，403/404 立即报。
    - ``wait_for(exc, attempt)``：可选的自定义等待秒数，覆盖指数退避——
      比如 429 优先用响应头里的 Retry-After。
    - 每次重试都记一条 WARNING 日志（第几次、什么错、等多久）。
    - 注意：等待即使是 0 秒也会调一次 ``time.sleep(0)``，这样测试里
      mock 掉 sleep 也能数出重试次数；行为上 ``sleep(0)`` 只是让出
      一下，不真的等待。
    """
    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: BaseException | None = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    # 二次判断说不重试（比如非 429 的 HTTP 错误），立即抛。
                    if retry_on is not None and not retry_on(exc, attempt):
                        raise
                    # 次数用完：把最后一次异常原样抛出去，不吞、不换类型。
                    if attempt >= max_retries:
                        raise
                    if wait_for is not None:
                        wait = wait_for(exc, attempt)
                    else:
                        wait = min(delay * (backoff ** attempt), max_delay)
                    if logger is not None:
                        logger.warning(
                            "%s 调用失败（%s），第 %d/%d 次重试，%.1f 秒后重试",
                            func.__qualname__, exc, attempt + 1, max_retries, wait,
                        )
                    time.sleep(wait)
            # 走不到这里：循环里要么返回，要么抛异常。留着是让类型检查闭嘴。
            assert last_exc is not None
            raise last_exc

        return wrapper  # type: ignore[return-value]

    return decorator


def timed(
    logger: logging.Logger | None = None,
    level: int = logging.DEBUG,
) -> Callable[[F], F]:
    """计时：记录一次调用花了多久，走 logging，不改变任何行为。

    原理：闭包记住日志器和级别；包装器在调用前后各读一次高精度计时器
    （``time.perf_counter``，单调、不受系统时间调整影响），差值就是耗时；
    ``finally`` 保证函数抛异常时也记一条，避免"慢调用恰好是失败调用"
    时查不到耗时。默认 DEBUG 级别——检索每题调一次，INFO 会把评测日志
    淹没；需要看耗时时把日志级别调到 DEBUG 即可。
    """
    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                log = logger or logging.getLogger(func.__module__)
                log.log(level, "%s 耗时 %.3f 秒", func.__qualname__, elapsed)

        return wrapper  # type: ignore[return-value]

    return decorator


def _make_hashable(obj: Any) -> Any:
    """把一个参数转成可哈希的等价物（供 ``memoize`` 算缓存键）。

    - dict -> 按键排序后的 (key, value) 元组；list/tuple -> 逐项转换后的
      元组；set/frozenset -> 按 repr 排序后的元组（内容相同即键相同，
      与原容器的顺序无关）。
    - 本来就可哈希的（str/int/None……）原样返回。
    - 其他不可哈希对象（比如自定义类）用 ``repr`` 兜底——两个内容相同
      的对象 repr 相同就能命中，不同就多算一次，不会错，只会少命中。
    """
    if isinstance(obj, dict):
        return ("dict", tuple(sorted(
            ((k, _make_hashable(v)) for k, v in obj.items()),
            key=lambda kv: repr(kv[0]),
        )))
    if isinstance(obj, (list, tuple)):
        return ("seq", tuple(_make_hashable(x) for x in obj))
    if isinstance(obj, (set, frozenset)):
        return ("set", tuple(sorted((_make_hashable(x) for x in obj), key=repr)))
    try:
        hash(obj)
    except TypeError:
        return ("repr", repr(obj))
    return obj


def _make_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, Any]:
    """调用参数 -> 缓存键：位置参数和关键字参数分开转，互不干扰。"""
    return (_make_hashable(args), _make_hashable(kwargs))


def memoize(maxsize: int = 128) -> Callable[[F], F]:
    """记忆化：同样参数的调用只算一次，后面直接返回缓存的结果。

    原理：闭包里放一张 ``OrderedDict`` 缓存表；包装器先拿参数算键，
    命中就返回旧结果并把该键移到队尾（最近用过），没命中就调用原函数、
    把结果存进表，表满时从队头踢掉最久没用的那条（LRU 淘汰）。

    适用边界（用之前先想清楚）：
    - 只用于**纯函数**：结果只由参数决定、无副作用、不读外部可变状态，
      否则缓存的结果可能是过期的。
    - 缓存的是**同一份对象**：返回值如果是 list/dict 这类可变对象，
      调用方拿到的是缓存里的那一份，改了它等于改了缓存——所以只缓存
      str/int/tuple 这类不可变结果，或调用方保证不改返回值。
    - 参数转不成键时（极少数自定义对象）不缓存、直接算，绝不报错。
    - ``maxsize`` 封顶防内存无限涨；``wrapper.cache_clear()`` 清空缓存，
      ``wrapper.cache_info()`` 看命中 / 未命中 / 当前大小。
    """
    def decorator(func: F) -> F:
        cache: OrderedDict[Any, Any] = OrderedDict()
        hits = 0
        misses = 0

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal hits, misses
            try:
                key = _make_key(args, kwargs)
            except TypeError:
                # 参数实在转不成键：不缓存，直接算一次。
                return func(*args, **kwargs)
            if key in cache:
                hits += 1
                cache.move_to_end(key)  # 最近用过，移到队尾保命。
                return cache[key]
            misses += 1
            result = func(*args, **kwargs)
            cache[key] = result
            if len(cache) > maxsize:
                cache.popitem(last=False)  # 队头是最久没用的，踢掉。
            return result

        def cache_clear() -> None:
            """清空缓存（测试隔离、或上游数据变了之后用）。"""
            nonlocal hits, misses
            cache.clear()
            hits = 0
            misses = 0

        def cache_info() -> dict[str, int]:
            """命中 / 未命中 / 当前大小 / 上限。"""
            return {"hits": hits, "misses": misses,
                    "size": len(cache), "maxsize": maxsize}

        wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
        wrapper.cache_info = cache_info  # type: ignore[attr-defined]
        return wrapper  # type: ignore[return-value]

    return decorator
