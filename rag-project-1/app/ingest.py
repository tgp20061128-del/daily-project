"""Ingest data/docs/*.md -> chunked index at data/index.json."""
import json
import logging
import os
from pathlib import Path

from app.chunk import chunk_text
from app.contexts import atomic_write_json_text
from app.retrieval import BM25

logger = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE / "data" / "docs"
INDEX_PATH = BASE / "data" / "index.json"


def build_index(docs_dir: str | Path = DOCS_DIR) -> list[dict[str, str]]:
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(chunk_text(text)):
            chunks.append({"doc_id": path.name, "chunk_id": f"{path.name}#{i}", "text": chunk})
    return chunks


def main() -> None:
    chunks = build_index()
    atomic_write_json_text(INDEX_PATH, json.dumps(chunks, ensure_ascii=False, indent=2))
    logger.info("indexed %s chunks from %s -> %s", len(chunks), DOCS_DIR, INDEX_PATH)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
