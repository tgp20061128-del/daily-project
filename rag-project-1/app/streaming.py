"""流式读取与分批迭代（Day 9 手写，生成器 / 迭代器 + 大文件处理）。

生成器（generator）是“能暂停的函数”：函数体里写了 ``yield``，调用它
并不执行，只返回一个生成器对象；每次 ``next()`` 才从上次 ``yield``
停住的地方继续跑，产出一个值又停住。所以：

- 惰性求值：不调用 ``next()`` 就一行文件也不读；消费多少才读多少，
  读到哪算到哪，内存里永远只留当前这一项。
- 组合：生成器可以接生成器——``batched(iter_jsonl(path), 50)`` 全程
  只留一批在内存里，不用先把整个文件读成 list。

两个工具的分工（各解决项目里一个真实问题）：
- ``iter_jsonl``：逐行惰性读 JSONL（评测题库、评测结果），坏行跳过
  并记日志，不直接崩。
- ``batched``：把任意可迭代对象按固定大小切成一批一批产出（评测
  分批跑、批量入库），最后一批可以不满。

注意：标准库 3.12+ 也有 ``itertools.batched``（产出 tuple），这里手写
是为了练生成器、并且产出可变的 list，调用方拿到一批可以直接改。
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def iter_jsonl(path: str | Path, *, skip_bad: bool = True, encoding: str = "utf-8") -> Iterator[dict[str, Any]]:
    """逐行惰性读一个 JSONL 文件，每行产出一个 dict。

    原理：这是一个生成器函数——调用它时文件还没打开，函数体一行也
    没执行；第一次 ``next()`` 才打开文件，之后每 ``next()`` 一次读一
    行、解析一行、产出一个 dict，再停住等下一次调用。文件读完（或
    生成器被回收）时 ``with`` 块退出，文件自动关闭。所以内存里永远
    只有当前这一行，10 万行的题库和 100 行的题库占的内存是一样的。

    - 空行直接跳过，不记日志——空行不是错。
    - 坏行（解析失败、或解析出来不是 dict）：``skip_bad=True``（默认）
      时记一条 WARNING（文件、行号、错误、行内容前 100 字）然后继续
      读下一行；``skip_bad=False`` 时把错误原样抛出去。
    - 文件不存在时，``FileNotFoundError`` 在第一次 ``next()`` 时才抛
      出来——这是生成器的语义：调用本身不执行函数体。
    - 提前 break 也不怕：生成器被回收时 ``with`` 块退出，文件照样
      关闭（CPython 靠引用计数，立即关闭）。
    """
    with open(path, encoding=encoding) as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                if not skip_bad:
                    raise
                logger.warning("跳过坏行 %s:%d（%s）：%s", path, lineno, e, line.strip()[:100])
                continue
            if not isinstance(item, dict):
                if not skip_bad:
                    raise ValueError(f"{path}:{lineno} 不是 JSON 对象：{line.strip()[:100]}")
                logger.warning("跳过坏行 %s:%d（不是 JSON 对象）：%s", path, lineno, line.strip()[:100])
                continue
            yield item


def batched(iterable: Iterable[T], batch_size: int) -> Iterator[list[T]]:
    """把任意可迭代对象按固定大小切成一批一批产出。

    原理：返回的迭代器也是惰性的——每次 ``next()`` 才从源头取下一批
    （最多 ``batch_size`` 个），攒满一批就产出，源头耗尽时把最后一批
    （可能不满）产出后结束。所以它也吃“流”：``batched(iter_jsonl(...))``
    全程只留一批在内存里，不用先把整个文件读成 list。

    - ``batch_size`` 必须 >= 1，否则立即 ``ValueError``（在调用时就
      检查，不等到第一次 ``next()``——参数错了就该马上报错）。
    - 空的可迭代对象一产也不出（不产出空 list）。
    - 最后一批不满也照常产出；刚好整除时不产出多余的空批。
    - 输入可以是任何可迭代对象：list、生成器、文件对象都行。
    """
    if batch_size < 1:
        raise ValueError(f"batch_size 必须 >= 1，得到 {batch_size}")
    return _batched(iterable, batch_size)


def _batched(iterable: Iterable[T], batch_size: int) -> Iterator[list[T]]:
    """``batched`` 的生成器本体（参数已在外层校验过）。"""
    batch: list[T] = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
