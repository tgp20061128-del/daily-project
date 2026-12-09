"""Context managers (Day 11): class-based and @contextmanager styles.

Three real tools, each wired into the project:

- ``atomic_write_text`` — write to a temp file in the same directory,
  ``os.replace`` it over the target only on success. A crash or an
  exception mid-write leaves the previous results file untouched
  instead of a truncated half-JSON. Used for every results/index
  write (evaluate, ragas_eval, ingest).
- ``temporary_env`` — set/delete environment variables for a block
  and restore the exact previous state afterwards, even on error.
- ``TimedBlock`` — class-based ``__enter__``/``__exit__`` timer;
  the block version of the Day 8 ``timed`` decorator, for timing a
  stretch of code that is not a whole function.

Exception-chaining notes live in the Day 11 prep notes; the rule
used across the clients is ``raise NewError(...) from e`` so the
original cause stays on ``__cause__`` instead of being lost.
"""
import logging
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import TextIO

logger = logging.getLogger(__name__)


@contextmanager
def atomic_write_text(path: str | Path, encoding: str = "utf-8") -> Iterator[TextIO]:
    """Yield a text file that atomically replaces ``path`` on success.

    The temp file lives in the target's directory so ``os.replace``
    is a same-filesystem rename (atomic). On any exception the temp
    file is removed and the original exception propagates unchanged
    — cleanup failure is chained onto it, never replaces it.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=target.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as cleanup_error:  # pragma: no cover - rare
            raise RuntimeError(
                f"atomic write to {target} failed and temp file "
                f"{tmp} could not be removed") from cleanup_error
        raise
    os.replace(tmp, target)


def atomic_write_json_text(path: str | Path, text: str) -> None:
    """One-shot convenience wrapper around :func:`atomic_write_text`."""
    with atomic_write_text(path) as f:
        f.write(text)


@contextmanager
def temporary_env(**overrides: str | None) -> Iterator[None]:
    """Set env vars for the block; ``None`` deletes. Restores exactly.

    Variables that did not exist before are removed again; variables
    that existed get their old value back — including when the block
    raises.
    """
    missing = object()
    previous: dict[str, str | object] = {
        key: os.environ.get(key, missing) for key in overrides}
    try:
        for key, value in overrides.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, old in previous.items():
            if old is missing:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old  # type: ignore[assignment]


class TimedBlock:
    """Time a ``with`` block and log the elapsed seconds on exit.

    ``__exit__`` returns ``False``: it observes, never suppresses.
    The elapsed time is also available as ``.elapsed`` after exit,
    and ``.failed`` records whether the block raised.
    """

    def __init__(self, name: str, log: logging.Logger | None = None) -> None:
        self.name = name
        self._log = log or logger
        self.elapsed: float | None = None
        self.failed = False
        self._start: float | None = None

    def __enter__(self) -> "TimedBlock":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None,
                 tb: TracebackType | None) -> bool:
        assert self._start is not None
        self.elapsed = time.perf_counter() - self._start
        self.failed = exc_type is not None
        self._log.info("%s %s in %.3fs", self.name,
                       "failed" if self.failed else "done", self.elapsed)
        return False


def sanitized_no_proxy(raw: str | None = None) -> str:
    """NO_PROXY value httpx can parse: drop unbracketed IPv6 literals.

    This sandbox sets NO_PROXY entries like ``fd8b:...::1`` and
    ``[::1]`` which httpx reads as host:port and raises InvalidURL
    on client construction (verified: bare ``::1`` parses, the
    bracketed form does not). Use with :func:`temporary_env` around client
    creation so the process env is restored afterwards::

        with temporary_env(NO_PROXY=sanitized_no_proxy(),
                           no_proxy=sanitized_no_proxy()):
            client = httpx.AsyncClient(...)
    """
    if raw is None:
        raw = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    kept = [e for e in (x.strip() for x in raw.split(","))
            if e and (":" not in e or e == "::1")]
    return ",".join(kept)
