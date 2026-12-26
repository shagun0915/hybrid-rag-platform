"""
The lexical search must OR the query's terms. With plainto_tsquery's
default AND, a natural-language question matched no chunk at all, so the
lexical half of hybrid search contributed nothing. No database needed: a
stand-in session captures the statement and we inspect the compiled SQL.
"""

import pytest
from sqlalchemy.dialects import postgresql

from app.services.retrieval.keyword_search import keyword_search


class _CapturingSession:
    statement = None

    async def execute(self, statement):
        self.statement = statement

        class _Empty:
            def all(self):
                return []

        return _Empty()


@pytest.mark.asyncio
async def test_lexical_query_joins_terms_with_or():
    db = _CapturingSession()
    assert await keyword_search(db, "how much annual revenue", top_k=5) == []

    compiled = db.statement.compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert "replace(CAST(plainto_tsquery(" in sql
    assert "AS TSQUERY" in sql
    assert {"&", "|"} <= {v for v in compiled.params.values() if isinstance(v, str)}


@pytest.mark.asyncio
async def test_document_filter_is_added_to_the_query_only_when_asked():
    import uuid

    db = _CapturingSession()
    await keyword_search(db, "revenue", top_k=5)
    assert "chunks.document_id =" not in str(db.statement.compile(dialect=postgresql.dialect())).split("WHERE")[1]

    wanted = uuid.uuid4()
    await keyword_search(db, "revenue", top_k=5, document_id=wanted)
    compiled = db.statement.compile(dialect=postgresql.dialect())
    assert "chunks.document_id =" in str(compiled).split("WHERE")[1]
    assert wanted in compiled.params.values()
