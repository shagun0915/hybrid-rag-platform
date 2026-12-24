"""
How much does each retrieval layer earn? Runs the golden questions
through keyword-only, vector-only, hybrid and hybrid + reranking, and
scores whether the quoted evidence for the answer lands in the top 5.

No LLM calls at all (no expansion, no reformulation, no generation), so
it costs no API quota and gives the same result every time for the same
corpus.

    docker compose exec api python -m app.services.evaluation.retrieval_comparison
"""

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.document import Chunk, Document
from app.services.evaluation.golden_dataset import GOLDEN_DATASET
from app.services.evaluation.metrics import normalize_for_match
from app.services.ingestion.embedder import embed_texts
from app.services.retrieval.hybrid_search import hybrid_search
from app.services.retrieval.keyword_search import keyword_search
from app.services.retrieval.reranker import rerank
from app.services.retrieval.vector_search import vector_search

TOP_N = 5
OUTPUT = Path(__file__).parent / "reports" / "retrieval_comparison.json"


def answer_rank(chunks: list[dict], case: dict) -> int | None:
    """1-based position at which the chunks read so far contain every
    piece of evidence, or None if they never do. Evidence is a list of
    groups: all groups are needed, any quote within a group will do."""
    missing = [[normalize_for_match(q) for q in group] for group in case["evidence"]]
    for position, chunk in enumerate(chunks, start=1):
        text = normalize_for_match(chunk["content"])
        missing = [group for group in missing if not any(q in text for q in group)]
        if not missing:
            return position
    return None


def score(ranks: list[int | None]) -> dict:
    """ranks: 1-based position of the first answer-bearing chunk per
    question, or None if it was not in the top N."""
    total = len(ranks)
    return {
        "found": sum(1 for r in ranks if r),
        "total": total,
        "mrr": round(sum(1 / r for r in ranks if r) / total, 3) if total else 0.0,
    }


async def _keyword_all_words(db, query_text: str) -> list[dict]:
    """The earlier keyword search, which required every word to match.
    Kept here only to measure what that bug cost."""
    tsvector = func.to_tsvector("english", Chunk.content)
    tsquery = func.plainto_tsquery("english", query_text)
    stmt = (
        select(Chunk, Document.filename)
        .join(Document, Chunk.document_id == Document.id)
        .where(tsvector.op("@@")(tsquery))
        .order_by(func.ts_rank(tsvector, tsquery).desc())
        .limit(TOP_N)
    )
    rows = (await db.execute(stmt)).all()
    return [{"filename": f, "content": c.content} for c, f in rows]


async def main() -> None:
    cases = [c for c in GOLDEN_DATASET if c.get("evidence")]
    methods = {
        "keyword_all_words": "Keyword, every word required (old)",
        "keyword": "Keyword",
        "vector": "Vector",
        "hybrid": "Hybrid (vector + keyword)",
        "hybrid_rerank": "Hybrid + reranking",
    }
    ranks: dict[str, list] = {m: [] for m in methods}
    questions = []

    async with AsyncSessionLocal() as db:
        for case in cases:
            question = case["question"]
            [vector] = await embed_texts([question])
            pool = await hybrid_search(db, question, vector, top_k=settings.retrieval_top_k)
            results = {
                "keyword_all_words": await _keyword_all_words(db, question),
                "keyword": await keyword_search(db, question, top_k=TOP_N),
                "vector": await vector_search(db, vector, top_k=TOP_N),
                "hybrid": pool[:TOP_N],
                "hybrid_rerank": await rerank(question, pool, top_n=TOP_N),
            }
            row = {"id": case["id"], "category": case["category"], "question": question, "ranks": {}}
            for method, chunks in results.items():
                rank = answer_rank(chunks[:TOP_N], case)
                ranks[method].append(rank)
                row["ranks"][method] = rank
            questions.append(row)
        chunk_count = (await db.execute(select(func.count(Chunk.id)))).scalar()

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "top_n": TOP_N,
        "chunks_in_corpus": chunk_count,
        "methods": [{"key": k, "label": v, **score(ranks[k])} for k, v in methods.items()],
        "questions": questions,
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for m in report["methods"]:
        print(f"{m['label']:36s} found {m['found']}/{m['total']}   MRR {m['mrr']}")
    for q in questions:
        print(f"  {q['id']:28s}", q["ranks"])


if __name__ == "__main__":
    asyncio.run(main())
