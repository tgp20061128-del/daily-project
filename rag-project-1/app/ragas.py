"""RAGAS-style retrieval metrics, computed from ground truth only.

No LLM is involved anywhere here: relevance is decided by the eval
set's ``expected_doc`` label, not by an LLM judge. That is exactly the
part of RAGAS that can be done without an API key -- and the part that
cannot (faithfulness, answer relevancy) needs a judge; the pure
formulas for those two live at the bottom of this module, and the
judges (deterministic fake / real LLM) live in app/ragas_judge.py.

Ground truth
------------
The eval set labels each question with ONE document (``expected_doc``);
there is no chunk-level label and no multi-chunk label. So the relevant
set for a question is defined as **all chunks of its expected doc**:

    relevant(chunk)  <=>  chunk["doc_id"] == expected_doc

Two consequences, stated plainly so the numbers are not misread:

1. Context recall is chunk coverage of the whole source doc, not
   "was the answer-bearing chunk found". With top_k=3 and a doc of N
   chunks, the best achievable recall is min(3, N) / N -- 1.0 for the
   two 2-chunk docs, only 3/16 = 0.1875 for the 16-chunk doc. The
   report therefore also gives ``max_recall_at_k`` (the mean of that
   ceiling over the scored items) so a recall of ~0.25 can be read
   against its ceiling instead of against 1.0.
2. The answer to a question usually lives in one chunk, so a recall
   below 1.0 does NOT mean the answer was missed -- Hit@3 / MRR are
   the numbers that say whether the right doc was found at all.

Context Precision follows the RAGAS definition: rank-weighted
precision over the retrieved list,

    CP = sum_{k=1..K} P@k * v_k / sum_{k=1..K} v_k

where v_k = 1 iff the k-th retrieved chunk is relevant and P@k is
precision among the first k retrieved chunks. The denominator is the
number of relevant chunks *in the retrieved list* (not in the whole
corpus), exactly as RAGAS defines it. With no relevant chunk
retrieved, CP = 0. This rewards putting relevant chunks early: a
relevant chunk at rank 1 counts more than the same chunk at rank 3.

Refusal items (expected_doc == "") are NOT scored here: refusing is a
gate decision, not a retrieval result. They are counted separately
(refusal correct / total) by the evaluation driver.
"""

import math
import re
from collections.abc import Sequence

TOP_K = 3


def _is_relevant(doc_id: str, expected_doc: str) -> bool:
    return bool(expected_doc) and doc_id == expected_doc


def context_precision(retrieved_doc_ids: list[str], expected_doc: str) -> float:
    """RAGAS Context Precision over a ranked list of doc ids.

    retrieved_doc_ids: doc ids in rank order (best first).
    Returns a float in [0, 1]; 0 when no retrieved chunk is relevant.
    """
    if not expected_doc or not retrieved_doc_ids:
        return 0.0
    relevant_so_far = 0
    weighted_sum = 0.0
    for k, doc_id in enumerate(retrieved_doc_ids, start=1):
        if _is_relevant(doc_id, expected_doc):
            relevant_so_far += 1
            weighted_sum += relevant_so_far / k
    if relevant_so_far == 0:
        return 0.0
    return weighted_sum / relevant_so_far


def context_recall(retrieved_doc_ids: list[str], expected_doc: str, n_chunks_in_doc: int) -> float | None:
    """RAGAS Context Recall: relevant chunks retrieved / chunks in doc.

    n_chunks_in_doc is the total chunk count of the expected doc.
    Returns 0.0 when nothing relevant was retrieved; None when the
    item has no ground-truth doc (refusal item -- caller must exclude
    those instead of scoring them).
    """
    if not expected_doc:
        return None
    if n_chunks_in_doc <= 0:
        return 0.0
    retrieved_relevant = sum(1 for d in retrieved_doc_ids if _is_relevant(d, expected_doc))
    return retrieved_relevant / n_chunks_in_doc


def max_recall_at_k(n_chunks_in_doc: int, k: int = TOP_K) -> float:
    """Ceiling of context_recall at top-k: min(k, N) / N."""
    if n_chunks_in_doc <= 0:
        return 0.0
    return min(k, n_chunks_in_doc) / n_chunks_in_doc


def reciprocal_rank(retrieved_doc_ids: list[str], expected_doc: str) -> float:
    """MRR contribution: 1 / rank of the first relevant chunk, else 0."""
    if not expected_doc:
        return 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if _is_relevant(doc_id, expected_doc):
            return 1.0 / rank
    return 0.0


def hit_at_k(retrieved_doc_ids: list[str], expected_doc: str, k: int) -> bool:
    """True when a relevant chunk appears within the first k results."""
    if not expected_doc:
        return False
    return any(_is_relevant(d, expected_doc) for d in retrieved_doc_ids[:k])


# ---------------------------------------------------------------------------
# Answer-side RAGAS metrics (faithfulness, answer relevancy).
#
# These are pure functions over a judge's output, exactly like the
# retrieval metrics above: they do not call any LLM and do not embed
# anything. The judge itself (fake or LLM) lives in app/ragas_judge.py,
# and score_answer() there wires judge + embeddings into these formulas.
# ---------------------------------------------------------------------------

_CITATION_RE = re.compile(r"\[[^\[\]]+:[^\[\]]+\]")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？；\n]+|[.!?;]\s+")


def split_sentences(text: str | None) -> list[str]:
    """Split an answer into claim-sized sentences.

    Splits on Chinese sentence terminators (。！？；) and newlines, plus
    English . ! ? ; followed by space. Citation markers like
    ``[01-rag-intro:chunk-1]`` are stripped first, so a sentence that
    is only a citation does not become a claim. Empty pieces are
    dropped. Deterministic, stdlib only -- the fake judge and the
    echo client both reuse it.
    """
    if not text:
        return []
    cleaned = _CITATION_RE.sub(" ", text)
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]


def faithfulness(verdicts: list[bool]) -> float | None:
    """RAGAS Faithfulness: supported claims / total claims.

    ``verdicts`` is a list of bools, one per claim in the answer.
    Returns None when there are no claims (empty answer) -- the caller
    must exclude the item instead of scoring it 0.
    """
    if not verdicts:
        return None
    return sum(1 for v in verdicts if v) / len(verdicts)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two embedding vectors, in [-1, 1].

    Returns 0.0 when either vector is all zeros (no direction to
    compare). Computed with explicit norms, not a bare dot product:
    the project's embeddings are not all L2-normalized (bge is,
    Chroma's default ONNX model is not).
    """
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    # Plain float, not numpy float32: the default ONNX embedding returns
    # float32 vectors, and a numpy scalar would break json.dumps when
    # answer relevancy is written to the results file.
    return float(dot / (na * nb))


def answer_relevancy(similarities: list[float]) -> float | None:
    """RAGAS Answer Relevancy: mean cosine similarity of the questions
    the judge generated from the answer against the original question.

    ``similarities`` is one cosine value per generated question.
    Returns None when no question was generated -- the caller must
    exclude the item instead of scoring it 0.
    """
    if not similarities:
        return None
    return sum(similarities) / len(similarities)
