"""Tests for the chunked-run support in app/ragas_eval.py: --start slicing.

Covers the pure slice helper, the CLI flags, and the slice flowing
through both drivers (retrieval run() and run_answer_metrics()) with
the fake judge / BM25 only -- no key, no network.
"""
import json
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluate import _load_items
from app.ragas_eval import QA_PATH, _slice_items, build_parser, run, run_answer_metrics


class TestSliceItems(unittest.TestCase):
    def setUp(self):
        self.items = list(range(100))

    def test_no_args_returns_all(self):
        self.assertEqual(_slice_items(self.items), self.items)

    def test_limit_only_takes_head(self):
        self.assertEqual(_slice_items(self.items, limit=5), [0, 1, 2, 3, 4])

    def test_start_only_skips_head(self):
        self.assertEqual(_slice_items(self.items, start=95), list(range(95, 100)))

    def test_start_and_limit_slice_middle(self):
        self.assertEqual(_slice_items(self.items, start=10, limit=10),
                         list(range(10, 20)))

    def test_last_chunk_short_tail(self):
        self.assertEqual(_slice_items(self.items, start=95, limit=10),
                         list(range(95, 100)))

    def test_start_at_end_is_empty(self):
        self.assertEqual(_slice_items(self.items, start=100, limit=10), [])

    def test_start_past_end_is_empty(self):
        self.assertEqual(_slice_items(self.items, start=150), [])

    def test_limit_zero_is_empty(self):
        self.assertEqual(_slice_items(self.items, start=10, limit=0), [])

    def test_negative_start_rejected(self):
        with self.assertRaises(ValueError):
            _slice_items(self.items, start=-1)

    def test_negative_limit_rejected(self):
        with self.assertRaises(ValueError):
            _slice_items(self.items, limit=-1)


class TestCliFlags(unittest.TestCase):
    def test_start_and_rewrite_only_parse(self):
        args = build_parser().parse_args([
            "--answer-metrics", "--judge", "llm", "--client", "vault",
            "--modes", "bm25", "--start", "30", "--limit", "10",
            "--rewrite-only", "--answers-out", "eval/chunks/x.json",
        ])
        self.assertEqual(args.start, 30)
        self.assertEqual(args.limit, 10)
        self.assertTrue(args.rewrite_only)
        self.assertTrue(args.answer_metrics)

    def test_start_defaults_to_zero_and_rewrite_only_off(self):
        args = build_parser().parse_args(["--answer-metrics"])
        self.assertEqual(args.start, 0)
        self.assertFalse(args.rewrite_only)


class TestSliceFlowsThroughDrivers(unittest.TestCase):
    """Slice [1:3] of qa_100 is fact-02, fact-03 (both answerable)."""

    def test_answer_metrics_scores_only_the_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "answers.json"
            results = run_answer_metrics(
                modes=["bm25"], limit=2, start=1, judge="fake",
                rewrite_both=False, out_path=out)
            mode = results["modes"]["bm25"]
            self.assertEqual(mode["n_scored"], 2)
            self.assertEqual(mode["errors"], 0)
            self.assertEqual([d["id"] for d in mode["details"]],
                             ["fact-02", "fact-03"])

    def test_answer_metrics_rewrite_only_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "answers.json"
            results = run_answer_metrics(
                modes=["bm25"], limit=2, start=1, judge="fake",
                rewrite_both=True, rewrite_only=True, out_path=out)
            self.assertEqual(list(results["modes"]), ["bm25+rewrite"])
            self.assertEqual([d["id"] for d in results["modes"]["bm25+rewrite"]["details"]],
                             ["fact-02", "fact-03"])

    def test_retrieval_run_scores_only_the_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ragas.json"
            results = run(modes=["bm25"], limit=2, start=1,
                          rewrite_both=False, out_path=out)
            mode = results["modes"]["bm25"]
            self.assertEqual(mode["n_scored"], 2)
            self.assertEqual([d["id"] for d in mode["details"]],
                             ["fact-02", "fact-03"])

    def test_slice_keeps_multi_turn_history(self):
        # multi-05 (idx 52) follows up on fact-05, which lives in an
        # earlier chunk: the sliced run must still see that history,
        # so the rewrite input matches the full run.
        from app.evaluate import _history_for
        all_items = _load_items(QA_PATH)
        sliced = _slice_items(all_items, start=50, limit=10)
        by_id_full = {it["id"]: it for it in all_items}
        by_id_sliced = {it["id"]: it for it in sliced}
        item = sliced[2]  # multi-05
        self.assertEqual(item["id"], "multi-05")
        self.assertEqual(_history_for(item, by_id_full, True),
                         ["RRF 融合分数的公式是什么？k 取多少？"])
        self.assertEqual(_history_for(item, by_id_sliced, True), [])


if __name__ == "__main__":
    unittest.main()
