"""
The RAG loop, end to end, as of Day 5:

  question
    -> agentic_retrieve:
         embed -> hybrid_search -> rerank
         -> confident enough? stop : reformulate query and retry
            (capped at settings.max_retrieval_attempts)
    -> generate_answer (LLM, grounded in the final reranked chunks only)
    -> answer + sources + retrieval_debug (what the agent actually tried)

Citation verification and the human-review queue are the remaining v2
items (see project README). Everything through Day 5 is now genuinely
agentic, not just a fixed pipeline — the system decides whether to retry
based on the outcome of its own previous step.
"""

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.concurrency import limit_concurrency
from app.core.database import get_db
from app.core.rate_limit import rate_limit
from app.core.redact import redact_contacts
from app.services.retrieval.agentic_retrieval import agentic_retrieve
from app.services.retrieval.context import select_context
from app.services.generation.answer import generate_answer, MissingAPIKeyError

router = APIRouter(prefix="/query", tags=["query"])


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    # Metadata filter: search only this document. Omit to search all.
    document_id: uuid.UUID | None = None
    # Which half of hybrid search to run; "hybrid" runs both.
    search_type: Literal["hybrid", "vector", "keyword"] = "hybrid"


def _preview(content: str) -> str:
    text = redact_contacts(content)
    return text[:200] + ("..." if len(text) > 200 else "")


@router.post("", dependencies=[Depends(rate_limit("query", settings.rate_limit_query_per_minute))])
async def query(request: QueryRequest, db: AsyncSession = Depends(get_db)):
    # Wraps the whole pipeline, not just generate_answer — found via a
    # real stress test (running eval with LLM-as-judge's doubled call
    # volume): agentic_retrieve() also makes an LLM call internally
    # (reformulate_query, when a second attempt fires), and that failure
    # was previously unhandled, falling through to a generic, unhelpful
    # 500 instead of the same clean 502 a generation failure produces.
    # Any LLM-related failure anywhere in this endpoint should look the
    # same to a caller: a clear 502 with a real error message, not one
    # clean error path and one opaque one depending on which step broke.
    #
    # limit_concurrency caps how many of these run their pipeline at
    # once — the per-minute rate limit above doesn't stop several ~30s
    # requests from overlapping in memory, which is what actually
    # triggered a real Render OOM restart on the free tier. See
    # app/core/concurrency.py.
    try:
        async with limit_concurrency("heavy", settings.max_concurrent_heavy_requests):
            retrieval_result = await agentic_retrieve(
                db, request.question, document_id=request.document_id, search_type=request.search_type
            )
            chunks = select_context(
                retrieval_result["chunks"], settings.min_source_score, settings.max_context_words
            )
            answer = await generate_answer(request.question, chunks)
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return {
        "question": request.question,
        "answer": answer,
        "sources": [
            {
                "filename": c["filename"],
                "chunk_index": c["chunk_index"],
                "rerank_score": c.get("rerank_score"),
                "content_preview": _preview(c["content"]),
                # The full excerpt, so the UI can show exactly what a
                # citation points at.
                "content": redact_contacts(c["content"])[:6000],
            }
            for c in chunks
        ],
        "retrieval_debug": {
            "attempts": retrieval_result["attempts"],
        },
    }
