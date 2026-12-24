"""
Document API.

Endpoints:
- POST   /documents/upload       -> ingest a file end-to-end (rate-limited)
- GET    /documents              -> list what's been uploaded, with status
- DELETE /documents/{id}         -> remove a document + its chunks
                                    (gated by ADMIN_TOKEN when set)
- GET    /documents/{id}/chunks  -> inspect how a document got chunked
                                    (this is your main debugging tool —
                                    "did chunking do something sane?" —
                                    long before there's any retrieval UI)
"""

import uuid

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.concurrency import limit_concurrency
from app.core.database import get_db
from app.core.rate_limit import rate_limit
from app.core.security import require_admin_token
from app.models.document import Document, Chunk
from app.services.ingestion.pipeline import ingest_document, FileTooLargeError
from app.services.ingestion.parser import UnsupportedFileType, EmptyDocumentError

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/upload",
    dependencies=[Depends(rate_limit("upload", settings.rate_limit_upload_per_minute))],
)
async def upload_document(
    file: UploadFile = File(...), db: AsyncSession = Depends(get_db)
):
    content = await file.read()

    try:
        # Caps concurrent uploads (default 1) — every chunk gets embedded
        # before the response returns, so two uploads running at once
        # double the in-memory embedding work at the same moment. Same
        # OOM-prevention reasoning as /query — see app/core/concurrency.py.
        async with limit_concurrency("heavy", settings.max_concurrent_heavy_requests):
            document = await ingest_document(
                db, filename=file.filename, content_type=file.content_type, content=content
            )
    except (UnsupportedFileType, EmptyDocumentError, FileTooLargeError) as exc:
        # Client's fault (bad input) -> 400, not 500. Distinguishing these
        # matters: a 500 tells the caller "we broke," a 400 tells them
        # "you sent something we can't process" — different fixes.
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "document_id": str(document.id),
        "filename": document.filename,
        "status": document.status,
        "chunk_count": document.chunk_count,
    }


@router.get("")
async def list_documents(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).order_by(Document.uploaded_at.desc()))
    documents = result.scalars().all()
    return [
        {
            "document_id": str(d.id),
            "filename": d.filename,
            "status": d.status,
            "chunk_count": d.chunk_count,
            "uploaded_at": d.uploaded_at,
            "error_message": d.error_message,
        }
        for d in documents
    ]


@router.delete("/{document_id}", dependencies=[Depends(require_admin_token)])
async def delete_document(document_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """
    Remove a document and all its chunks from the corpus.

    Uploads are otherwise add-only, which means a half-ingested file (an
    upload that timed out mid-chunking on a constrained host, say) has no
    way to be cleaned up except raw SQL. This gives the demo UI a delete
    button and the API a symmetric operation to the upload.

    Chunks are deleted explicitly rather than relying on the FK's
    ON DELETE CASCADE — the delete then works the same whether or not the
    database enforces the cascade, and it stays a single transaction.
    """
    doc_result = await db.execute(select(Document).where(Document.id == document_id))
    document = doc_result.scalar_one_or_none()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    filename = document.filename
    await db.execute(delete(Chunk).where(Chunk.document_id == document_id))
    await db.execute(delete(Document).where(Document.id == document_id))
    await db.commit()

    return {"deleted": str(document_id), "filename": filename}


@router.get("/{document_id}/chunks")
async def get_document_chunks(document_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    doc_result = await db.execute(select(Document).where(Document.id == document_id))
    document = doc_result.scalar_one_or_none()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    chunk_result = await db.execute(
        select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
    )
    chunks = chunk_result.scalars().all()

    return {
        "document_id": str(document.id),
        "filename": document.filename,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "chunk_index": c.chunk_index,
                "token_count": c.token_count,
                # Preview only — dumping the full embedding vector (384
                # floats) into a JSON response is noise, not signal, for
                # a human debugging chunking quality.
                "content_preview": c.content[:300] + ("..." if len(c.content) > 300 else ""),
                "embedding_dimensions": len(c.embedding),
            }
            for c in chunks
        ],
    }
