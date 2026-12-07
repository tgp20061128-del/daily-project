"""Tests for app/streaming.py: iter_jsonl / batched (Day 9).

No network, no key: JSONL tests use temp files; the VectorStore test
uses the cached ONNX embedding on 5 tiny docs.
"""
import json
import logging
import tempfile
import unittest
from pathlib import Path
import sys
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluate import _load_items
from app.streaming import batched, iter_jsonl

BASE = Path(__file__).resolve().parent.parent


def _write_jsonl(tmpdir, lines):
    """Write lines (str) to a temp .jsonl file, return its Path."""
    path = Path(tmpdir) / "t.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestIterJsonl(unittest.TestCase):
    def test_yields_dicts_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(tmp, ['{"id": 1}', '{"id": 2}', '{"id": 3}'])
            self.assertEqual(list(iter_jsonl(path)),
                             [{"id": 1}, {"id": 2}, {"id": 3}])

    def test_blank_lines_skipped_silently(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(tmp, ['{"id": 1}', '', '   ', '{"id": 2}'])
            self.assertEqual(list(iter_jsonl(path)), [{"id": 1}, {"id": 2}])

    def test_bad_line_skipped_with_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(tmp, ['{"id": 1}', 'not json at all', '{"id": 2}'])
            with self.assertLogs("app.streaming", level="WARNING") as cm:
                items = list(iter_jsonl(path))
            self.assertEqual([it["id"] for it in items], [1, 2])
            self.assertTrue(any("坏行" in msg and ":2" in msg for msg in cm.output))

    def test_bad_line_raises_when_skip_bad_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(tmp, ['{"id": 1}', '{broken'])
            with self.assertRaises(json.JSONDecodeError):
                list(iter_jsonl(path, skip_bad=False))

    def test_non_dict_line_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(tmp, ['{"id": 1}', '[1, 2, 3]', '{"id": 2}'])
            with self.assertLogs("app.streaming", level="WARNING"):
                items = list(iter_jsonl(path))
            self.assertEqual([it["id"] for it in items], [1, 2])

    def test_non_dict_line_raises_when_skip_bad_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(tmp, ['[1, 2, 3]'])
            with self.assertRaises(ValueError):
                list(iter_jsonl(path, skip_bad=False))

    def test_file_open_is_deferred(self):
        # 创建生成器不抛错：文件还没打开；第一次 next() 才打开并报错。
        gen = iter_jsonl("/definitely/not/here.jsonl")
        with self.assertRaises(FileNotFoundError):
            next(gen)

    def test_open_called_only_on_first_next(self):
        data = '{"a": 1}\n{"a": 2}\n'
        m = mock.mock_open(read_data=data)
        with mock.patch("builtins.open", m):
            gen = iter_jsonl("fake.jsonl")
            m.assert_not_called()
            self.assertEqual(next(gen), {"a": 1})
            m.assert_called_once()

    def test_empty_file_yields_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(tmp, [])
            self.assertEqual(list(iter_jsonl(path)), [])

    def test_file_closed_after_exhaustion(self):
        data = '{"a": 1}\n'
        m = mock.mock_open(read_data=data)
        with mock.patch("builtins.open", m):
            list(iter_jsonl("fake.jsonl"))
            m.return_value.__exit__.assert_called_once()


class TestBatched(unittest.TestCase):
    def test_exact_division(self):
        self.assertEqual(list(batched(range(6), 2)), [[0, 1], [2, 3], [4, 5]])

    def test_remainder_in_last_batch(self):
        self.assertEqual(list(batched(range(5), 2)), [[0, 1], [2, 3], [4]])

    def test_batch_larger_than_input(self):
        self.assertEqual(list(batched([1, 2], 10)), [[1, 2]])

    def test_empty_iterable_yields_nothing(self):
        self.assertEqual(list(batched([], 3)), [])

    def test_invalid_batch_size_raises_immediately(self):
        # 参数校验在调用时就做，不等到第一次 next()。
        with self.assertRaises(ValueError):
            batched([1, 2, 3], 0)
        with self.assertRaises(ValueError):
            batched([1, 2, 3], -2)

    def test_pulls_lazily(self):
        pulled = []

        def source():
            for i in range(10):
                pulled.append(i)
                yield i

        batches = batched(source(), 3)
        self.assertEqual(pulled, [])  # 还没取
        self.assertEqual(next(batches), [0, 1, 2])
        self.assertEqual(pulled, [0, 1, 2])  # 只取了第一批

    def test_accepts_generator_input(self):
        self.assertEqual(list(batched((i for i in range(4)), 3)), [[0, 1, 2], [3]])

    def test_batches_are_lists(self):
        batch = next(batched([1, 2, 3], 2))
        self.assertIsInstance(batch, list)


class TestWiring(unittest.TestCase):
    def test_load_items_qa_100_matches_manual_parse(self):
        qa = BASE / "eval" / "qa_100.jsonl"
        expected = [json.loads(line) for line in qa.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(_load_items(qa), expected)
        self.assertEqual(len(expected), 100)

    def test_load_items_qa_seed_20_matches_manual_parse(self):
        qa = BASE / "eval" / "qa_seed_20.jsonl"
        expected = [json.loads(line) for line in qa.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(_load_items(qa), expected)
        self.assertEqual(len(expected), 20)

    def test_load_items_skips_bad_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(tmp, ['{"id": 1}', '{broken', '', '{"id": 2}'])
            with self.assertLogs("app.streaming", level="WARNING"):
                items = _load_items(path)
            self.assertEqual([it["id"] for it in items], [1, 2])

    def test_vectorstore_batched_add(self):
        # 把一批大小 mock 成 2：5 个文档分 3 次写入，最终集合必须完整。
        from app.retrieval import VectorStore

        docs = [
            {"doc_id": "rag.md", "chunk_id": "rag.md#0", "text": "检索增强生成 RAG 先检索文档再生成答案"},
            {"doc_id": "weather.md", "chunk_id": "weather.md#0", "text": "今天天气晴朗适合出门散步"},
            {"doc_id": "cook.md", "chunk_id": "cook.md#0", "text": "做饭先热锅再放油翻炒青菜"},
            {"doc_id": "football.md", "chunk_id": "football.md#0", "text": "足球比赛下半场换人调整战术"},
            {"doc_id": "music.md", "chunk_id": "music.md#0", "text": "学钢琴每天练音阶和琶音"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("app.retrieval.CHROMA_ADD_BATCH_SIZE", 2):
                store = VectorStore(docs, Path(tmp) / "chroma")
            self.assertEqual(store._collection.count(), 5)
            hits = store.search("什么是 RAG 检索增强生成", top_k=1)
            self.assertEqual(hits[0][0]["doc_id"], "rag.md")

    def test_iter_jsonl_and_batched_compose(self):
        qa20 = BASE / "eval" / "qa_seed_20.jsonl"
        batches = list(batched(iter_jsonl(qa20), 3))
        self.assertEqual([len(b) for b in batches], [3, 3, 3, 3, 3, 3, 2])
        flat = [it for b in batches for it in b]
        self.assertEqual(flat, _load_items(qa20))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    unittest.main()
